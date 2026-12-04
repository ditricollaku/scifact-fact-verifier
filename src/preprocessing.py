"""Download SciFact, build corpus/claim tables, stratified train/val split, integrity checks, save Parquet.

Usage:
    python -m src.preprocessing --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from models.utils import load_config


def download_scifact(url: str, raw_dir: Path) -> Path:
    """Download and extract the official SciFact archive unless it is already present."""
    extracted = raw_dir / "data"
    if (extracted / "corpus.jsonl").exists():
        return extracted
    raw_dir.mkdir(parents=True, exist_ok=True)
    tar_path = raw_dir / "data.tar.gz"
    urllib.request.urlretrieve(url, tar_path)
    with tarfile.open(tar_path, "r:gz") as tar:
        try:
            tar.extractall(path=raw_dir, filter="data")
        except TypeError:  # Python < 3.12
            tar.extractall(path=raw_dir)
    tar_path.unlink()
    return extracted


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dicts."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_claim_label(claim: Dict[str, Any]) -> str:
    """Claim-level verdict: SUPPORT, CONTRADICT, NOT_ENOUGH_INFO (no evidence) or MIXED (conflicting abstracts)."""
    evidence = claim.get("evidence", {})
    if not evidence:
        return "NOT_ENOUGH_INFO"
    labels = {ev["label"] for evs in evidence.values() for ev in evs}
    return "MIXED" if len(labels) > 1 else next(iter(labels))


def build_corpus_df(corpus: List[Dict[str, Any]]) -> pd.DataFrame:
    """Clean titles/sentences and build the full abstract text used for retrieval."""
    rows = []
    for doc in corpus:
        title = doc["title"].strip()
        sentences = [s.strip() for s in doc["abstract"] if s.strip()]
        full_text = f"{title}. " + " ".join(sentences)
        rows.append({
            "doc_id": int(doc["doc_id"]),
            "title": title,
            "sentences": sentences,
            "full_text": full_text,
            "num_sentences": len(sentences),
            "word_count": len(full_text.split()),
            "structured": bool(doc.get("structured", False)),
        })
    return pd.DataFrame(rows)


def build_claims_df(claims: List[Dict[str, Any]]) -> pd.DataFrame:
    """Flatten SciFact claims into one row per claim with gold documents and rationale JSON."""
    rows = []
    for c in claims:
        evidence = c.get("evidence", {})
        rationales = {
            str(d): [{"sentences": [int(i) for i in ev["sentences"]], "label": ev["label"]} for ev in evs]
            for d, evs in evidence.items()
        }
        text = c["claim"].strip()
        rows.append({
            "claim_id": int(c["id"]),
            "claim": text,
            "claim_word_count": len(text.split()),
            "label": get_claim_label(c),
            "gold_doc_ids": [int(d) for d in evidence.keys()],
            "num_gold_docs": len(evidence),
            "num_rationales": sum(len(v) for v in rationales.values()),
            "cited_doc_ids": [int(d) for d in c.get("cited_doc_ids", [])],
            "rationales_json": json.dumps(rationales),
        })
    return pd.DataFrame(rows)


def check_integrity(corpus_df: pd.DataFrame, splits: Dict[str, pd.DataFrame]) -> None:
    """Assert no claim leakage across splits, no MIXED labels, and valid gold doc ids / sentence indices."""
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert set(splits[a]["claim_id"]).isdisjoint(splits[b]["claim_id"]), f"{a}/{b} leakage"
    n_sents = dict(zip(corpus_df["doc_id"], corpus_df["num_sentences"]))
    for name, df in splits.items():
        assert (df["label"] != "MIXED").all(), f"MIXED labels in {name}"
        for rj in df["rationales_json"]:
            for d, evs in json.loads(rj).items():
                assert int(d) in n_sents, f"Missing doc {d} in {name}"
                for ev in evs:
                    assert all(0 <= s < n_sents[int(d)] for s in ev["sentences"]), f"Bad sentence index in doc {d}"


def prepare_data(cfg: Dict[str, Any], root: Path = Path(".")) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Full preprocessing: returns (corpus, train, val, test) and writes them to data/processed."""
    raw = download_scifact(cfg["data"]["scifact_url"], root / cfg["paths"]["raw_dir"])
    corpus_df = build_corpus_df(load_jsonl(raw / "corpus.jsonl"))
    train_full = build_claims_df(load_jsonl(raw / "claims_train.jsonl"))
    test_df = build_claims_df(load_jsonl(raw / "claims_dev.jsonl"))  # labelled dev set = held-out test
    train_df, val_df = train_test_split(
        train_full, test_size=cfg["data"]["val_size"], random_state=cfg["seed"], stratify=train_full["label"]
    )
    train_df, val_df = train_df.reset_index(drop=True), val_df.reset_index(drop=True)
    check_integrity(corpus_df, {"train": train_df, "val": val_df, "test": test_df})

    out = root / cfg["paths"]["processed_dir"]
    out.mkdir(parents=True, exist_ok=True)
    corpus_df.to_parquet(out / "corpus.parquet", index=False)
    train_df.to_parquet(out / "claims_train.parquet", index=False)
    val_df.to_parquet(out / "claims_val.parquet", index=False)
    test_df.to_parquet(out / "claims_test.parquet", index=False)
    return corpus_df, train_df, val_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SciFact data")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    corpus, tr, va, te = prepare_data(load_config(args.config))
    print(f"Corpus: {len(corpus)} | Train: {len(tr)} | Val: {len(va)} | Test: {len(te)}")


if __name__ == "__main__":
    main()
