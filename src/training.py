"""Train the Stage 2 sentence selector and the Stage 3 DeBERTa-v3 verifier (v2 recipe from the notebook).

Usage:
    python -m src.training --config configs/config.yaml --stage all        # selector, then verifier
    python -m src.training --config configs/config.yaml --stage selector
    python -m src.training --config configs/config.yaml --stage verifier   # needs a trained selector
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from models.advanced import DenseRetriever, SentenceSelector, Verifier
from models.utils import (
    LABEL2ID,
    build_candidates,
    format_evidence,
    format_sentence,
    get_device,
    load_config,
    set_seed,
)
from src.evaluation import evaluate_sentence_extraction, gold_sentence_set
from src.preprocessing import prepare_data


# ---------------------------------------------------------------- data loading
def load_processed(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed Parquet tables, running preprocessing first if they are missing."""
    proc = Path(cfg["paths"]["processed_dir"])
    if not (proc / "claims_train.parquet").exists():
        return prepare_data(cfg)
    return tuple(pd.read_parquet(proc / f) for f in  # type: ignore[return-value]
                 ["corpus.parquet", "claims_train.parquet", "claims_val.parquet", "claims_test.parquet"])


def dense_candidates(cfg: Dict[str, Any], corpus_df: pd.DataFrame, claims: Sequence[str]) -> List[List[int]]:
    """Top-k BGE-base document ids per claim (the Val-selected Stage 1 retriever, w_dense = 1.0)."""
    r = cfg["retrieval"]
    retriever = DenseRetriever(
        corpus_df["doc_id"].tolist(), corpus_df["full_text"].tolist(), model_name=r["dense_model"],
        query_prefix=r["query_prefix"], cache_path=r["embeddings_cache"],
    )
    return [[d for d, _ in res] for res in retriever.retrieve(list(claims), top_k=r["top_k_docs"])]


# ---------------------------------------------------------------- generic loop
def fit_pair_classifier(
    model: nn.Module,
    tokenizer,
    first: Sequence[str],
    second: Sequence[str],
    labels: Sequence[float],
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    eval_fn: Callable[[nn.Module], float],
    *,
    max_len: int,
    truncation: str,
    lr: float,
    epochs: int,
    batch_size: int,
    grad_accum: int = 1,
    float_labels: bool = False,
) -> Tuple[nn.Module, float]:
    """Fine-tune a sequence classifier on (first, second) pairs; keep the epoch with the best eval_fn score."""
    device = get_device()
    model = model.float().to(device)
    encs = []
    for a, b, y in zip(first, second, labels):
        enc = tokenizer(a, b, truncation=truncation, max_length=max_len)
        enc["labels"] = float(y) if float_labels else int(y)
        encs.append(enc)
    loader = DataLoader(encs, batch_size=batch_size, shuffle=True,
                        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = (len(loader) // grad_accum + 1) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total), total)

    best_score, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        running = 0.0
        for step, batch in enumerate(loader, start=1):
            y = batch.pop("labels").to(device)
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
            loss = loss_fn(logits, y) / grad_accum
            loss.backward()
            running += loss.item() * grad_accum
            if step % grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
        score = eval_fn(model)
        print(f"  epoch {epoch}/{epochs} | loss {running / len(loader):.4f} | val score {score:.4f}")
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_score


# ---------------------------------------------------------------- Stage 2 selector
def build_selector_pairs(
    train_df: pd.DataFrame,
    dense_docs: Sequence[Sequence[int]],
    doc_title: Dict[int, str],
    doc_sents: Dict[int, List[str]],
    seed: int = 42,
) -> Tuple[List[str], List[str], List[float]]:
    """Positives = gold rationale sentences; negatives = other sentences of gold abstracts
    + 3 random sentences of the top non-gold abstract (or of the top abstract for NEI claims)."""
    rng = random.Random(seed)
    claims, texts, labels = [], [], []

    def add_random_negs(claim: str, d: int) -> None:
        sents = list(doc_sents[d])
        rng.shuffle(sents)
        for s in sents[:3]:
            claims.append(claim)
            texts.append(format_sentence(doc_title[d], s))
            labels.append(0.0)

    for (_, row), retrieved in zip(train_df.iterrows(), dense_docs):
        gold_sents = gold_sentence_set(row["rationales_json"])
        gold_docs = {int(d) for d in json.loads(row["rationales_json"])}
        if gold_docs:
            for d in gold_docs:
                for i, s in enumerate(doc_sents[d]):
                    claims.append(row["claim"])
                    texts.append(format_sentence(doc_title[d], s))
                    labels.append(1.0 if (d, i) in gold_sents else 0.0)
            non_gold = [int(d) for d in retrieved[:5] if int(d) not in gold_docs]
            if non_gold:
                add_random_negs(row["claim"], non_gold[0])
        else:
            add_random_negs(row["claim"], int(retrieved[0]))
    return claims, texts, labels


def score_all(selector: SentenceSelector, claims: Sequence[str], doc_lists: Sequence[Sequence[int]],
              doc_title: Dict[int, str], doc_sents: Dict[int, List[str]], top_n_docs: int) -> List[List[Dict[str, Any]]]:
    """Rank all sentences of the top_n_docs abstracts for every claim."""
    return [selector.score(c, build_candidates(d, doc_title, doc_sents, top_n_docs)) for c, d in zip(claims, doc_lists)]


def train_selector(cfg, corpus_df, train_df, val_df, train_docs, val_docs) -> SentenceSelector:
    """Fine-tune the Cross-Encoder on SciFact rationales (best epoch by Val Evidence F1@3)."""
    s = cfg["selector"]
    set_seed(cfg["seed"])
    doc_title = dict(zip(corpus_df["doc_id"], corpus_df["title"]))
    doc_sents = {int(d): list(x) for d, x in zip(corpus_df["doc_id"], corpus_df["sentences"])}

    claims, texts, labels = build_selector_pairs(train_df, train_docs, doc_title, doc_sents, cfg["seed"])
    n_pos = int(sum(labels))
    print(f"Selector pairs: {len(labels)} (pos={n_pos}, neg={len(labels) - n_pos})")
    tok = AutoTokenizer.from_pretrained(s["base_model"])
    model = AutoModelForSequenceClassification.from_pretrained(s["base_model"])
    pos_weight = torch.tensor([min((len(labels) - n_pos) / max(n_pos, 1), s["pos_weight_cap"])], device=get_device())
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def eval_fn(m: nn.Module) -> float:
        sel = SentenceSelector(m, tok, max_len=s["max_len"], truncation="longest_first")
        ranked = score_all(sel, val_df["claim"].tolist(), val_docs, doc_title, doc_sents, s["top_n_docs"])
        return evaluate_sentence_extraction(val_df["rationales_json"].tolist(), ranked, top_k=3)["Evid F1"]

    model, best = fit_pair_classifier(
        model, tok, claims, texts, labels, lambda lg, y: bce(lg.squeeze(-1), y.float()), eval_fn,
        max_len=s["max_len"], truncation="longest_first", lr=s["lr"], epochs=s["epochs"],
        batch_size=s["batch_size"], float_labels=True,
    )
    Path(s["path"]).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(s["path"])
    tok.save_pretrained(s["path"])
    print(f"Saved selector to {s['path']} (best Val Evidence F1@3 = {best:.4f})")
    return SentenceSelector(model, tok, max_len=s["max_len"], truncation="longest_first")


# ---------------------------------------------------------------- Stage 3 verifier
def build_verifier_train_data(
    train_df: pd.DataFrame,
    train_ranked: Sequence[Sequence[Dict[str, Any]]],
    hard_negs: Dict[int, List[Dict[str, Any]]],
    doc_title: Dict[int, str],
    doc_sents: Dict[int, List[str]],
    top_k: int,
    max_hard_negs: int,
    seed: int,
) -> Tuple[List[str], List[str], List[int]]:
    """v2 recipe: gold-padded contexts, plus retrieved contexts when they contain a gold sentence,
    plus selector-picked sentences from the top non-gold abstract as hard NOT_ENOUGH_INFO examples."""
    evs, claims, labels, pool = [], [], [], []
    for (_, row), ranked in zip(train_df.iterrows(), train_ranked):
        label = LABEL2ID[row["label"]]
        gold = gold_sentence_set(row["rationales_json"])
        if not gold:
            evs.append(format_evidence(ranked, top_k))
            claims.append(row["claim"])
            labels.append(label)
            continue
        selected, seen = [], set()
        for d_str, ev_list in json.loads(row["rationales_json"]).items():
            d = int(d_str)
            for i in sorted({i for ev in ev_list for i in ev["sentences"]}):
                if (d, i) not in seen and len(selected) < top_k:
                    selected.append(format_sentence(doc_title[d], doc_sents[d][i]))
                    seen.add((d, i))
        for s in ranked:
            key = (int(s["doc_id"]), int(s["sent_idx"]))
            if key not in seen and len(selected) < top_k:
                selected.append(format_sentence(str(s["title"]), str(s["text"])))
                seen.add(key)
        evs.append(" ".join(selected))
        claims.append(row["claim"])
        labels.append(label)

        top = list(ranked)[:top_k]
        if gold & {(int(s["doc_id"]), int(s["sent_idx"])) for s in top}:
            evs.append(format_evidence(top, top_k))
            claims.append(row["claim"])
            labels.append(label)
        cid = int(row["claim_id"])
        if cid in hard_negs:
            pool.append((format_evidence(hard_negs[cid], top_k), row["claim"]))

    random.Random(seed).shuffle(pool)
    for ev, c in pool[:max_hard_negs]:
        evs.append(ev)
        claims.append(c)
        labels.append(LABEL2ID["NOT_ENOUGH_INFO"])
    return evs, claims, labels


def train_verifier(cfg, corpus_df, train_df, val_df, train_docs, val_docs, selector: SentenceSelector) -> Verifier:
    """Fine-tune DeBERTa-v3-NLI with the v2 recipe (best epoch by Val Macro-F1)."""
    v = cfg["verifier"]
    k, n_docs = v["top_k_sents"], cfg["selector"]["top_n_docs"]
    doc_title = dict(zip(corpus_df["doc_id"], corpus_df["title"]))
    doc_sents = {int(d): list(x) for d, x in zip(corpus_df["doc_id"], corpus_df["sentences"])}

    train_ranked = score_all(selector, train_df["claim"].tolist(), train_docs, doc_title, doc_sents, n_docs)
    val_ranked = score_all(selector, val_df["claim"].tolist(), val_docs, doc_title, doc_sents, n_docs)
    hard_negs: Dict[int, List[Dict[str, Any]]] = {}
    for (_, row), docs in zip(train_df.iterrows(), train_docs):
        gold_docs = {int(d) for d in json.loads(row["rationales_json"])}
        non_gold = [int(d) for d in docs[:6] if int(d) not in gold_docs]
        if gold_docs and non_gold:
            hard_negs[int(row["claim_id"])] = selector.score(row["claim"], build_candidates([non_gold[0]], doc_title, doc_sents, 1))

    tr_ev, tr_cl, y_tr = build_verifier_train_data(train_df, train_ranked, hard_negs, doc_title, doc_sents,
                                                   k, v["max_hard_negs"], v["seed"])
    va_ev = [format_evidence(r, k) for r in val_ranked]
    y_val = np.array([LABEL2ID[l] for l in val_df["label"]])
    print(f"Verifier train size: {len(y_tr)} (class counts {np.bincount(y_tr, minlength=3).tolist()})")

    set_seed(v["seed"])
    tok = AutoTokenizer.from_pretrained(v["base_model"])
    model = AutoModelForSequenceClassification.from_pretrained(v["base_model"], num_labels=3, ignore_mismatched_sizes=True)
    counts = np.bincount(y_tr, minlength=3)
    weights = torch.tensor(len(y_tr) / (3.0 * counts), dtype=torch.float32, device=get_device())
    ce = nn.CrossEntropyLoss(weight=weights, label_smoothing=v["label_smoothing"])

    def eval_fn(m: nn.Module) -> float:
        ver = Verifier(m, tok, max_len=v["max_len"], truncation="only_first")
        preds = ver.predict_proba(va_ev, val_df["claim"].tolist()).argmax(axis=1)
        return float(f1_score(y_val, preds, average="macro", zero_division=0))

    model, best = fit_pair_classifier(
        model, tok, tr_ev, tr_cl, y_tr, lambda lg, y: ce(lg, y.long()), eval_fn,
        max_len=v["max_len"], truncation="only_first", lr=v["lr"], epochs=v["epochs"],
        batch_size=v["batch_size"], grad_accum=v["grad_accum"],
    )
    Path(v["path"]).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(v["path"])
    tok.save_pretrained(v["path"])
    print(f"Saved verifier to {v['path']} (best Val Macro-F1 = {best:.4f})")
    return Verifier(model, tok, max_len=v["max_len"], truncation="only_first")


# ---------------------------------------------------------------- CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="Train SciFact sentence selector and verifier")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--stage", choices=["selector", "verifier", "all"], default="all")
    args = parser.parse_args()

    cfg = load_config(args.config)
    corpus_df, train_df, val_df, _ = load_processed(cfg)
    train_docs = dense_candidates(cfg, corpus_df, train_df["claim"].tolist())
    val_docs = dense_candidates(cfg, corpus_df, val_df["claim"].tolist())

    if args.stage in ("selector", "all"):
        selector = train_selector(cfg, corpus_df, train_df, val_df, train_docs, val_docs)
    else:
        selector = SentenceSelector.from_pretrained(cfg["selector"]["path"], max_len=cfg["selector"]["max_len"])
    if args.stage in ("verifier", "all"):
        train_verifier(cfg, corpus_df, train_df, val_df, train_docs, val_docs, selector)


if __name__ == "__main__":
    main()
