"""Shared utilities: label maps, seeding, device selection, tokenization, evidence formatting, config loading."""
from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Union

import numpy as np
import torch
import yaml

LABEL2ID: Dict[str, int] = {"SUPPORT": 0, "NOT_ENOUGH_INFO": 1, "CONTRADICT": 2}
ID2LABEL: Dict[int, str] = {v: k for k, v in LABEL2ID.items()}


def set_seed(seed: int = 42) -> None:
    """Fix Python, NumPy and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return the best available accelerator (CUDA, Apple MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def simple_tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer used by BM25 and lexical features."""
    return re.findall(r"[a-z0-9]+", text.lower())


def format_sentence(title: str, text: str) -> str:
    """Prefix a sentence with its abstract title so entities and acronyms keep their context."""
    return f"{title}: {text}"


def format_evidence(sents: Iterable[Mapping[str, Any]], top_k: int) -> str:
    """Concatenate the top_k scored sentences (dicts with 'title' and 'text') into one evidence string."""
    return " ".join(format_sentence(str(s["title"]), str(s["text"])) for s in list(sents)[:top_k])


def build_candidates(
    doc_ids: Iterable[int],
    doc_title: Mapping[int, str],
    doc_sents: Mapping[int, List[str]],
    top_n_docs: int = 3,
) -> List[Dict[str, Any]]:
    """Expand the first top_n_docs abstracts into sentence candidates (doc_id, sent_idx, title, text)."""
    cands: List[Dict[str, Any]] = []
    for d in list(doc_ids)[:top_n_docs]:
        d = int(d)
        for i, sent in enumerate(doc_sents[d]):
            cands.append({"doc_id": d, "sent_idx": i, "title": doc_title[d], "text": sent})
    return cands


def load_config(path: Union[str, Path] = "configs/config.yaml") -> Dict[str, Any]:
    """Load the YAML project configuration."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
