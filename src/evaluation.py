"""Evaluation metrics: retrieval, sentence-level evidence, claim-level verification, significance tests."""
from __future__ import annotations

import json
from typing import Callable, Dict, Iterable, Sequence, Set, Tuple

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score

from models.utils import LABEL2ID


def gold_sentence_set(rationales_json: str) -> Set[Tuple[int, int]]:
    """All gold (doc_id, sent_idx) rationale pairs of a claim."""
    rats = json.loads(rationales_json)
    return {(int(d), int(s)) for d, evs in rats.items() for ev in evs for s in ev["sentences"]}


def evaluate_retrieval(
    gold_doc_lists: Sequence[Iterable[int]],
    ranked_doc_lists: Sequence[Sequence[int]],
    ks: Sequence[int] = (1, 3, 5, 10, 20),
) -> Dict[str, float]:
    """Recall@k, Precision@k (k<=5) and MRR@10 over claims that have gold documents."""
    recalls = {k: [] for k in ks}
    precisions = {k: [] for k in ks if k <= 5}
    mrr = []
    for gold_iter, preds in zip(gold_doc_lists, ranked_doc_lists):
        gold = {int(d) for d in gold_iter}
        if not gold:
            continue
        preds = [int(d) for d in preds]
        for k in ks:
            hits = len(gold.intersection(preds[:k]))
            recalls[k].append(hits / len(gold))
            if k in precisions:
                precisions[k].append(hits / k)
        mrr.append(next((1.0 / r for r, d in enumerate(preds[:10], start=1) if d in gold), 0.0))
    out = {f"R@{k}": float(np.mean(v)) for k, v in recalls.items()}
    out.update({f"P@{k}": float(np.mean(v)) for k, v in precisions.items()})
    out["MRR@10"] = float(np.mean(mrr)) if mrr else 0.0
    return out


def evaluate_sentence_extraction(
    rationales_jsons: Sequence[str],
    ranked_sents: Sequence[Sequence[Dict[str, object]]],
    top_k: int = 3,
) -> Dict[str, float]:
    """Micro Evidence Precision/Recall/F1@k and Hit@k (any gold sentence retrieved) on claims with evidence."""
    tp = fp = fn = 0
    hits = []
    for rj, sents in zip(rationales_jsons, ranked_sents):
        gold = gold_sentence_set(rj)
        if not gold:
            continue
        preds = {(int(s["doc_id"]), int(s["sent_idx"])) for s in list(sents)[:top_k]}
        inter = len(gold & preds)
        tp, fp, fn = tp + inter, fp + len(preds) - inter, fn + len(gold) - inter
        hits.append(float(inter > 0))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"Evid Precision": p, "Evid Recall": r, "Evid F1": f1, "Hit@k": float(np.mean(hits)) if hits else 0.0}


def claim_level_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    rationales_jsons: Sequence[str],
    ranked_sents: Sequence[Sequence[Dict[str, object]]],
    top_k: int = 2,
) -> Dict[str, float]:
    """Accuracy, Macro-F1, per-class F1 and FEVER-style Strict Score
    (correct verdict AND, for SUPPORT/CONTRADICT, >=1 gold sentence among the top_k evidence)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    per_class = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    strict = 0
    for yt, yp, rj, sents in zip(y_true, y_pred, rationales_jsons, ranked_sents):
        if yt != yp:
            continue
        if yt == LABEL2ID["NOT_ENOUGH_INFO"]:
            strict += 1
        else:
            preds = {(int(s["doc_id"]), int(s["sent_idx"])) for s in list(sents)[:top_k]}
            strict += int(bool(gold_sentence_set(rj) & preds))
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Macro-F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "F1 (SUP)": float(per_class[0]),
        "F1 (NEI)": float(per_class[1]),
        "F1 (CON)": float(per_class[2]),
        "Strict Score": strict / len(y_true) if len(y_true) else 0.0,
    }


def mcnemar_exact(y_true: Sequence[int], pred_a: Sequence[int], pred_b: Sequence[int]) -> Tuple[int, int, float]:
    """Two-sided exact McNemar test. Returns (#A right & B wrong, #A wrong & B right, p-value)."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    n01, n10 = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    p = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
    return n01, n10, p


def bootstrap_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float]:
    """95% percentile bootstrap confidence interval of a metric."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = [metric_fn(y_true[idx], y_pred[idx]) for idx in (rng.integers(0, n, size=n) for _ in range(n_boot))]
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-F1 helper for bootstrap_ci."""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
