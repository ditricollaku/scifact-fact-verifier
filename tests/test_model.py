"""Unit tests for preprocessing, model forward passes and evaluation metrics.

Run from the repository root:  python -m pytest tests -q
Tiny randomly initialised models are used so the tests run offline on CPU in seconds;
integration tests with the real checkpoints are skipped when models/ is empty.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from models.advanced import SentenceSelector, Verifier, reciprocal_rank_fusion
from models.baseline import BM25Retriever, TfidfLogRegVerifier, score_sentences_bm25
from models.utils import ID2LABEL, LABEL2ID, build_candidates, format_evidence, simple_tokenize
from src.evaluation import (
    bootstrap_ci,
    claim_level_metrics,
    evaluate_retrieval,
    evaluate_sentence_extraction,
    gold_sentence_set,
    macro_f1,
    mcnemar_exact,
)
from src.inference import validate_claim
from src.preprocessing import build_claims_df, build_corpus_df, check_integrity, get_claim_label

ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------ fixtures
RAW_CORPUS = [
    {"doc_id": 1, "title": " Aspirin and stroke ", "abstract": ["Aspirin reduces stroke risk.", "  ", "Bleeding increased."], "structured": False},
    {"doc_id": 2, "title": "Vitamin D", "abstract": ["Vitamin D had no effect on fractures."], "structured": True},
]
RAW_CLAIMS = [
    {"id": 10, "claim": "Aspirin reduces stroke risk.", "evidence": {"1": [{"sentences": [0], "label": "SUPPORT"}]}, "cited_doc_ids": [1]},
    {"id": 11, "claim": "Vitamin D prevents fractures.", "evidence": {"2": [{"sentences": [0], "label": "CONTRADICT"}]}, "cited_doc_ids": [2]},
    {"id": 12, "claim": "Coffee cures cancer.", "evidence": {}, "cited_doc_ids": [1]},
]


@pytest.fixture
def tiny_tokenizer(tmp_path: Path) -> BertTokenizer:
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "aspirin", "reduces", "stroke", "risk", "vitamin", "d", ":", "."]
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(words), encoding="utf-8")
    return BertTokenizer(str(vocab))


def tiny_bert(num_labels: int, vocab_size: int = 13) -> BertForSequenceClassification:
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=vocab_size, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=64, num_labels=num_labels)
    return BertForSequenceClassification(cfg)


# ------------------------------------------------------------------ preprocessing
def test_get_claim_label() -> None:
    assert get_claim_label(RAW_CLAIMS[0]) == "SUPPORT"
    assert get_claim_label(RAW_CLAIMS[1]) == "CONTRADICT"
    assert get_claim_label(RAW_CLAIMS[2]) == "NOT_ENOUGH_INFO"
    mixed = {"evidence": {"1": [{"sentences": [0], "label": "SUPPORT"}], "2": [{"sentences": [0], "label": "CONTRADICT"}]}}
    assert get_claim_label(mixed) == "MIXED"


def test_build_corpus_df_cleans_text() -> None:
    df = build_corpus_df(RAW_CORPUS)
    row = df[df["doc_id"] == 1].iloc[0]
    assert row["title"] == "Aspirin and stroke"
    assert row["num_sentences"] == 2  # blank sentence removed
    assert row["full_text"].startswith("Aspirin and stroke. Aspirin reduces")


def test_build_claims_df_and_integrity() -> None:
    corpus = build_corpus_df(RAW_CORPUS)
    claims = build_claims_df(RAW_CLAIMS)
    assert claims["label"].tolist() == ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]
    assert claims.loc[0, "gold_doc_ids"] == [1]
    assert gold_sentence_set(claims.loc[0, "rationales_json"]) == {(1, 0)}
    check_integrity(corpus, {"train": claims.iloc[:2], "test": claims.iloc[2:]})
    with pytest.raises(AssertionError):
        check_integrity(corpus, {"a": claims, "b": claims.iloc[:1]})  # leakage


def test_integrity_catches_bad_sentence_index() -> None:
    bad = [{"id": 1, "claim": "x y z", "evidence": {"2": [{"sentences": [5], "label": "SUPPORT"}]}}]
    with pytest.raises(AssertionError):
        check_integrity(build_corpus_df(RAW_CORPUS), {"train": build_claims_df(bad)})


def test_simple_tokenize_and_format() -> None:
    assert simple_tokenize("IL-6 Levels, 2x!") == ["il", "6", "levels", "2x"]
    sents = [{"title": "T", "text": "a."}, {"title": "U", "text": "b."}, {"title": "V", "text": "c."}]
    assert format_evidence(sents, 2) == "T: a. U: b."
    cands = build_candidates([2, 1], {1: "A", 2: "B"}, {1: ["s1", "s2"], 2: ["t1"]}, top_n_docs=1)
    assert cands == [{"doc_id": 2, "sent_idx": 0, "title": "B", "text": "t1"}]


def test_validate_claim() -> None:
    assert validate_claim("  Aspirin   reduces stroke  ") == "Aspirin reduces stroke"
    for bad in ["", "   ", None, "too short", "word " * 200]:
        with pytest.raises(ValueError):
            validate_claim(bad)


# ------------------------------------------------------------------ retrieval
def test_bm25_ranks_lexical_match_first() -> None:
    r = BM25Retriever([1, 2, 3], ["aspirin stroke risk", "vitamin d bone", "coffee and tea"])
    res = r.retrieve(["aspirin and stroke"], top_k=2)[0]
    assert res[0][0] == 1 and len(res) == 2


def test_rrf_pure_dense_keeps_dense_order() -> None:
    sparse = [[(1, 9.0), (2, 5.0), (3, 1.0)]]
    dense = [[(3, 0.9), (2, 0.8), (1, 0.1)]]
    assert [d for d, _ in reciprocal_rank_fusion(sparse, dense, w_dense=1.0)[0]] == [3, 2, 1]
    assert [d for d, _ in reciprocal_rank_fusion(sparse, dense, w_dense=0.0)[0]] == [1, 2, 3]


def test_bm25_sentence_scoring() -> None:
    # >= 3 sentences: with only 2, BM25 IDF is ~0 for any term occurring in one of them
    texts = ["bleeding increased", "aspirin reduces stroke", "patients were recruited", "follow up lasted years"]
    cands = [{"doc_id": 1, "sent_idx": i, "title": "t", "text": t} for i, t in enumerate(texts)]
    ranked = score_sentences_bm25("does aspirin reduce stroke", cands)
    assert ranked[0]["sent_idx"] == 1
    assert score_sentences_bm25("x", []) == []


# ------------------------------------------------------------------ model forward passes
def test_verifier_forward_pass(tiny_tokenizer: BertTokenizer) -> None:
    ver = Verifier(tiny_bert(3), tiny_tokenizer, max_len=32, truncation="only_first", device=torch.device("cpu"))
    probs = ver.predict_proba(["aspirin reduces stroke .", "vitamin d ."], ["aspirin reduces risk", "vitamin d"])
    assert probs.shape == (2, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)
    assert ver.predict_proba([], []).shape == (0, 3)


def test_selector_scores_and_sorts(tiny_tokenizer: BertTokenizer) -> None:
    sel = SentenceSelector(tiny_bert(1), tiny_tokenizer, max_len=32, truncation="longest_first", device=torch.device("cpu"))
    cands = [{"doc_id": 1, "sent_idx": i, "title": "aspirin", "text": t} for i, t in enumerate(["stroke risk .", "vitamin d ."])]
    ranked = sel.score("aspirin reduces stroke", cands)
    assert len(ranked) == 2
    assert ranked[0]["score"] >= ranked[1]["score"]
    assert all(0.0 <= r["prob"] <= 1.0 for r in ranked)
    assert sel.score("aspirin", []) == []


def test_tfidf_baseline_fits_and_predicts() -> None:
    claims = ["aspirin reduces stroke", "vitamin d prevents fractures", "coffee cures cancer"] * 4
    evs = ["aspirin reduces stroke risk", "vitamin d had no effect", "tea and biscuits"] * 4
    y = [0, 2, 1] * 4
    model = TfidfLogRegVerifier().fit(claims, evs, [1.0, 0.5, -2.0] * 4, y)
    preds = model.predict(claims[:3], evs[:3], [1.0, 0.5, -2.0])
    assert preds.shape == (3,) and set(preds) <= {0, 1, 2}


# ------------------------------------------------------------------ metrics
def test_retrieval_metrics() -> None:
    m = evaluate_retrieval([[1], [2, 3], []], [[1, 5, 6], [9, 3, 2]], ks=(1, 3))
    assert m["R@1"] == pytest.approx(0.5)          # claim 1 hit, claim 2 miss (NEI claim skipped)
    assert m["R@3"] == pytest.approx(1.0)
    assert m["P@1"] == pytest.approx(0.5)
    assert m["MRR@10"] == pytest.approx((1.0 + 0.5) / 2)


def test_sentence_extraction_metrics() -> None:
    rj = [json.dumps({"1": [{"sentences": [0, 2], "label": "SUPPORT"}]}), json.dumps({})]
    ranked = [[{"doc_id": 1, "sent_idx": 0}, {"doc_id": 1, "sent_idx": 1}], [{"doc_id": 4, "sent_idx": 0}]]
    m = evaluate_sentence_extraction(rj, ranked, top_k=2)
    assert m["Evid Precision"] == pytest.approx(0.5)
    assert m["Evid Recall"] == pytest.approx(0.5)
    assert m["Evid F1"] == pytest.approx(0.5)
    assert m["Hit@k"] == pytest.approx(1.0)


def test_claim_level_metrics_strict_score() -> None:
    rj = [json.dumps({"1": [{"sentences": [0], "label": "SUPPORT"}]}),
          json.dumps({"2": [{"sentences": [3], "label": "CONTRADICT"}]}),
          json.dumps({})]
    ranked = [[{"doc_id": 1, "sent_idx": 0}], [{"doc_id": 2, "sent_idx": 0}], []]
    y_true = [LABEL2ID["SUPPORT"], LABEL2ID["CONTRADICT"], LABEL2ID["NOT_ENOUGH_INFO"]]
    m = claim_level_metrics(y_true, y_true, rj, ranked, top_k=1)
    assert m["Accuracy"] == pytest.approx(1.0)
    assert m["Strict Score"] == pytest.approx(2 / 3)  # correct CONTRADICT verdict but gold sentence missed


def test_mcnemar_and_bootstrap() -> None:
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    assert mcnemar_exact(y, y, y) == (0, 0, 1.0)
    n01, n10, p = mcnemar_exact(y, y, (y + 1) % 3)
    assert (n01, n10) == (8, 0) and p < 0.01
    lo, hi = bootstrap_ci(y, y, macro_f1, n_boot=50)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_label_maps_are_consistent() -> None:
    assert all(ID2LABEL[i] == lbl for lbl, i in LABEL2ID.items())
    assert LABEL2ID["NOT_ENOUGH_INFO"] == 1  # matches the MNLI 'neutral' index of the base NLI model


# ------------------------------------------------------------------ integration (real checkpoints)
VERIFIER_DIR = ROOT / "models" / "deberta_verifier_best"
SELECTOR_DIR = ROOT / "models" / "sentence_selector_best"


@pytest.mark.skipif(not VERIFIER_DIR.exists(), reason="trained verifier checkpoint not available")
def test_trained_verifier_supports_obvious_entailment() -> None:
    ver = Verifier.from_pretrained(VERIFIER_DIR, device=torch.device("cpu"))
    probs = ver.predict_proba(
        ["Aspirin trial: Daily aspirin significantly reduced the risk of stroke compared with placebo."],
        ["Aspirin reduces the risk of stroke."],
    )
    assert probs.shape == (1, 3)
    assert int(probs.argmax()) == LABEL2ID["SUPPORT"]


@pytest.mark.skipif(not SELECTOR_DIR.exists(), reason="trained selector checkpoint not available")
def test_trained_selector_prefers_relevant_sentence() -> None:
    sel = SentenceSelector.from_pretrained(SELECTOR_DIR, device=torch.device("cpu"))
    cands = [
        {"doc_id": 1, "sent_idx": 0, "title": "Aspirin trial", "text": "Patients were recruited from 12 hospitals."},
        {"doc_id": 1, "sent_idx": 1, "title": "Aspirin trial", "text": "Aspirin significantly reduced the risk of stroke."},
    ]
    assert sel.score("Aspirin reduces the risk of stroke.", cands)[0]["sent_idx"] == 1
