"""Advanced components: BGE dense retriever, RRF fusion, fine-tuned Cross-Encoder sentence selector, DeBERTa-v3 NLI verifier."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from models.utils import format_sentence, get_device

PathLike = Union[str, Path]


class DenseRetriever:
    """Bi-encoder retriever with L2-normalized embeddings (cosine similarity via dot product)."""

    def __init__(
        self,
        doc_ids: Sequence[int],
        texts: Optional[Sequence[str]] = None,
        model_name: str = "BAAI/bge-base-en-v1.5",
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
        cache_path: Optional[PathLike] = None,
        device: Optional[torch.device] = None,
        batch_size: int = 64,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.doc_ids = list(doc_ids)
        self.query_prefix = query_prefix
        self.model = SentenceTransformer(model_name, device=str(device or get_device()))
        cache = Path(cache_path) if cache_path else None
        if cache is not None and cache.exists():
            self.doc_embeddings = np.load(cache).astype(np.float32)
        else:
            if texts is None:
                raise ValueError("texts are required when no embedding cache exists")
            self.doc_embeddings = self.model.encode(
                list(texts), batch_size=batch_size, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=True,
            ).astype(np.float32)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, self.doc_embeddings)
        if len(self.doc_embeddings) != len(self.doc_ids):
            raise ValueError("Embedding cache does not match the corpus size")

    def retrieve(self, queries: Sequence[str], top_k: int = 50) -> List[List[Tuple[int, float]]]:
        """Return the top_k (doc_id, cosine similarity) pairs per query, best first."""
        top_k = min(top_k, len(self.doc_ids))
        q = self.model.encode(
            [self.query_prefix + x for x in queries], normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        ).astype(np.float32)
        results = []
        for row in q @ self.doc_embeddings.T:
            idx = np.argpartition(row, -top_k)[-top_k:]
            idx = idx[np.argsort(row[idx])[::-1]]
            results.append([(self.doc_ids[i], float(row[i])) for i in idx])
        return results


def reciprocal_rank_fusion(
    sparse_results: Sequence[Sequence[Tuple[int, float]]],
    dense_results: Sequence[Sequence[Tuple[int, float]]],
    w_dense: float = 1.0,
    k0: int = 60,
    top_k: int = 20,
) -> List[List[Tuple[int, float]]]:
    """Weighted RRF: score(d) = (1 - w_dense) / (k0 + rank_bm25) + w_dense / (k0 + rank_dense)."""
    fused = []
    for sp, dn in zip(sparse_results, dense_results):
        scores: Dict[int, float] = {}
        for r, (d, _) in enumerate(sp, start=1):
            scores[d] = scores.get(d, 0.0) + (1.0 - w_dense) / (k0 + r)
        for r, (d, _) in enumerate(dn, start=1):
            scores[d] = scores.get(d, 0.0) + w_dense / (k0 + r)
        fused.append(sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k])
    return fused


class _PairClassifier:
    """Shared batched, dynamically padded inference for (text_a, text_b) sequence classifiers."""

    def __init__(self, model, tokenizer, max_len: int, truncation: str, device: Optional[torch.device] = None) -> None:
        self.device = device or get_device()
        self.model = model.float().to(self.device).eval()
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.truncation = truncation
        self.collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    @torch.no_grad()
    def logits(self, first: Sequence[str], second: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Return raw logits with shape (n, num_labels)."""
        if len(first) == 0:
            return np.zeros((0, self.model.config.num_labels), dtype=np.float32)
        encs = [
            self.tokenizer(a, b, truncation=self.truncation, max_length=self.max_len)
            for a, b in zip(first, second)
        ]
        out = []
        for batch in DataLoader(encs, batch_size=batch_size, collate_fn=self.collator):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            out.append(self.model(**batch).logits.float().cpu().numpy())
        return np.concatenate(out, axis=0)

    def num_parameters(self) -> int:
        """Total parameter count (for the demo's model-size display)."""
        return int(sum(p.numel() for p in self.model.parameters()))


class SentenceSelector(_PairClassifier):
    """Cross-Encoder fine-tuned on SciFact rationales: scores (claim, 'title: sentence') relevance."""

    @classmethod
    def from_pretrained(cls, path: PathLike, max_len: int = 256, device: Optional[torch.device] = None) -> "SentenceSelector":
        tok = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForSequenceClassification.from_pretrained(str(path))
        return cls(model, tok, max_len=max_len, truncation="longest_first", device=device)

    def score(self, claim: str, candidates: Sequence[Dict[str, object]], batch_size: int = 128) -> List[Dict[str, object]]:
        """Score candidate sentences (dicts with doc_id, sent_idx, title, text) and return them best first."""
        texts = [format_sentence(str(c["title"]), str(c["text"])) for c in candidates]
        logit = self.logits([claim] * len(texts), texts, batch_size=batch_size)[:, 0] if texts else np.zeros(0)
        prob = 1.0 / (1.0 + np.exp(-logit))
        ranked = [{**c, "score": float(l), "prob": float(p)} for c, l, p in zip(candidates, logit, prob)]
        return sorted(ranked, key=lambda x: x["score"], reverse=True)


class Verifier(_PairClassifier):
    """DeBERTa-v3 NLI verifier: (evidence, claim) -> SUPPORT / NOT_ENOUGH_INFO / CONTRADICT."""

    @classmethod
    def from_pretrained(cls, path: PathLike, max_len: int = 320, device: Optional[torch.device] = None) -> "Verifier":
        tok = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForSequenceClassification.from_pretrained(str(path))
        return cls(model, tok, max_len=max_len, truncation="only_first", device=device)

    def predict_proba(self, evidences: Sequence[str], claims: Sequence[str], batch_size: int = 16) -> np.ndarray:
        """Return class probabilities with shape (n, 3) in label-id order."""
        logits = self.logits(evidences, claims, batch_size=batch_size)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)
