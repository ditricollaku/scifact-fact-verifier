"""Baseline components: BM25 document retriever, BM25 sentence scorer and TF-IDF + Logistic Regression verifier."""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from models.utils import simple_tokenize

NEGATION_RE = re.compile(r"\b(no|not|never|lack|without|inhibit)\b")


class BM25Retriever:
    """Okapi BM25 sparse retriever over the abstract corpus."""

    def __init__(self, doc_ids: Sequence[int], texts: Sequence[str]) -> None:
        self.doc_ids = list(doc_ids)
        self.bm25 = BM25Okapi([simple_tokenize(t) for t in texts])

    def retrieve(self, queries: Sequence[str], top_k: int = 50) -> List[List[Tuple[int, float]]]:
        """Return the top_k (doc_id, score) pairs for each query, best first."""
        top_k = min(top_k, len(self.doc_ids))
        results = []
        for q in queries:
            scores = self.bm25.get_scores(simple_tokenize(q))
            top_idx = np.argpartition(scores, -top_k)[-top_k:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
            results.append([(self.doc_ids[i], float(scores[i])) for i in top_idx])
        return results


def score_sentences_bm25(claim: str, candidates: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Rank candidate sentences (dicts with doc_id, sent_idx, title, text) against a claim with BM25."""
    if not candidates:
        return []
    scores = BM25Okapi([simple_tokenize(str(c["text"])) for c in candidates]).get_scores(simple_tokenize(claim))
    ranked = [{**c, "score": float(s)} for c, s in zip(candidates, scores)]
    return sorted(ranked, key=lambda x: x["score"], reverse=True)


def lexical_features(claims: Sequence[str], evidences: Sequence[str], top1_scores: Sequence[float]) -> csr_matrix:
    """Claim coverage, Jaccard overlap, Stage 2 top-1 score and a claim negation flag."""
    feats = []
    for c, e, sc in zip(claims, evidences, top1_scores):
        ct, et = set(simple_tokenize(c)), set(simple_tokenize(e))
        inter = len(ct & et)
        feats.append([
            inter / (len(ct) or 1),
            inter / (len(ct | et) or 1),
            float(sc),
            float(bool(NEGATION_RE.search(c.lower()))),
        ])
    return csr_matrix(np.array(feats, dtype=np.float32))


class TfidfLogRegVerifier:
    """Baseline 1: TF-IDF n-grams over 'claim [SEP] evidence' plus lexical overlap features."""

    def __init__(self, max_features: int = 5000, C: float = 1.0, seed: int = 42) -> None:
        self.tfidf = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), sublinear_tf=True)
        self.clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=C, random_state=seed)

    def _features(self, claims: Sequence[str], evidences: Sequence[str], top1: Sequence[float], fit: bool) -> csr_matrix:
        texts = [f"{c} [SEP] {e}" for c, e in zip(claims, evidences)]
        tf = self.tfidf.fit_transform(texts) if fit else self.tfidf.transform(texts)
        return hstack([tf, lexical_features(claims, evidences, top1)]).tocsr()

    def fit(self, claims: Sequence[str], evidences: Sequence[str], top1: Sequence[float], labels: Sequence[int]) -> "TfidfLogRegVerifier":
        """Fit the vectorizer and classifier."""
        self.clf.fit(self._features(claims, evidences, top1, fit=True), np.asarray(labels))
        return self

    def predict(self, claims: Sequence[str], evidences: Sequence[str], top1: Sequence[float]) -> np.ndarray:
        """Predict label ids (0=SUPPORT, 1=NEI, 2=CONTRADICT)."""
        return self.clf.predict(self._features(claims, evidences, top1, fit=False))
