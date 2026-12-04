"""End-to-end inference: claim -> retrieved abstracts -> evidence sentences -> verdict.

Usage:
    python -m src.inference --claim "Vitamin D supplementation reduces fracture risk."
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from models.advanced import DenseRetriever, SentenceSelector, Verifier, reciprocal_rank_fusion
from models.baseline import BM25Retriever
from models.utils import ID2LABEL, build_candidates, format_evidence, load_config


def validate_claim(claim: Any, min_words: int = 3, max_chars: int = 500) -> str:
    """Return the stripped claim or raise ValueError with a user-facing message."""
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Please enter a claim.")
    claim = " ".join(claim.split())
    if len(claim.split()) < min_words:
        raise ValueError(f"The claim is too short: use at least {min_words} words.")
    if len(claim) > max_chars:
        raise ValueError(f"The claim is too long: keep it under {max_chars} characters (one sentence).")
    return claim


class FactVerificationPipeline:
    """Loads the corpus and the three stages once, then verifies claims in real time."""

    def __init__(self, cfg: Dict[str, Any], root: Path = Path(".")) -> None:
        self.cfg = cfg
        r, s, v = cfg["retrieval"], cfg["selector"], cfg["verifier"]
        corpus = pd.read_parquet(root / cfg["paths"]["processed_dir"] / "corpus.parquet")
        self.doc_title = dict(zip(corpus["doc_id"], corpus["title"]))
        self.doc_sents = {int(d): list(x) for d, x in zip(corpus["doc_id"], corpus["sentences"])}
        doc_ids, texts = corpus["doc_id"].tolist(), corpus["full_text"].tolist()

        self.dense = DenseRetriever(doc_ids, texts, model_name=r["dense_model"], query_prefix=r["query_prefix"],
                                    cache_path=root / r["embeddings_cache"])
        self.bm25: Optional[BM25Retriever] = BM25Retriever(doc_ids, texts) if r["w_dense"] < 1.0 else None
        self.selector = SentenceSelector.from_pretrained(s["path"], max_len=s["max_len"])
        self.verifier = Verifier.from_pretrained(v["path"], max_len=v["max_len"])

    @classmethod
    def from_config(cls, path: str = "configs/config.yaml") -> "FactVerificationPipeline":
        return cls(load_config(path))

    def model_info(self) -> Dict[str, float]:
        """Parameter counts (millions) of the neural components."""
        dense_params = sum(p.numel() for p in self.dense.model.parameters())
        return {
            "retriever_M": dense_params / 1e6,
            "selector_M": self.selector.num_parameters() / 1e6,
            "verifier_M": self.verifier.num_parameters() / 1e6,
        }

    def retrieve(self, claim: str) -> List[int]:
        """Stage 1: ranked document ids (dense, or weighted RRF if w_dense < 1)."""
        r = self.cfg["retrieval"]
        dense = self.dense.retrieve([claim], top_k=r["top_k_docs"])
        if self.bm25 is None:
            return [d for d, _ in dense[0]]
        sparse = self.bm25.retrieve([claim], top_k=r["top_k_docs"])
        return [d for d, _ in reciprocal_rank_fusion(sparse, dense, r["w_dense"], r["k0"], r["top_k_docs"])[0]]

    def verify(self, claim: str) -> Dict[str, Any]:
        """Run the full pipeline and return verdict, probabilities, evidence and per-stage latency (ms)."""
        inf = self.cfg["inference"]
        claim = validate_claim(claim, inf["min_claim_words"], inf["max_claim_chars"])
        k, n_docs = self.cfg["verifier"]["top_k_sents"], self.cfg["selector"]["top_n_docs"]
        timings: Dict[str, float] = {}

        t0 = time.perf_counter()
        doc_ids = self.retrieve(claim)
        timings["retrieval_ms"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        ranked = self.selector.score(claim, build_candidates(doc_ids, self.doc_title, self.doc_sents, n_docs))
        timings["selection_ms"] = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        evidence_text = format_evidence(ranked, k)
        probs = self.verifier.predict_proba([evidence_text], [claim])[0]
        timings["verification_ms"] = (time.perf_counter() - t2) * 1000
        timings["total_ms"] = (time.perf_counter() - t0) * 1000

        pred = int(probs.argmax())
        return {
            "claim": claim,
            "label": ID2LABEL[pred],
            "probabilities": {ID2LABEL[i]: float(p) for i, p in enumerate(probs)},
            "evidence": ranked[:k],
            "candidates": ranked[: max(k, 5)],
            "retrieved_docs": [{"doc_id": d, "title": self.doc_title[d]} for d in doc_ids[:n_docs]],
            "evidence_text": evidence_text,
            "timings": timings,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a scientific claim against SciFact")
    parser.add_argument("--claim", required=True)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    out = FactVerificationPipeline.from_config(args.config).verify(args.claim)
    out.pop("candidates")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
