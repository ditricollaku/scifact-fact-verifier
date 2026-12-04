"""Download the trained models and the processed corpus + embeddings from the Hugging Face Hub.

Usage (from the repository root):
    python data/scripts/download_assets.py [--config configs/config.yaml]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

from models.utils import load_config  # noqa: E402

ASSET_FILES = ["corpus.parquet", "corpus_bge_base_embs.npy"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch models and corpus assets from the Hugging Face Hub")
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    hub = cfg["hub"]

    for repo_id, local_dir in [
        (hub["selector_repo"], cfg["selector"]["path"]),
        (hub["verifier_repo"], cfg["verifier"]["path"]),
    ]:
        print(f"Downloading {repo_id} -> {local_dir}")
        snapshot_download(repo_id=repo_id, local_dir=str(ROOT / local_dir))

    processed = ROOT / cfg["paths"]["processed_dir"]
    processed.mkdir(parents=True, exist_ok=True)
    for fname in ASSET_FILES:
        print(f"Downloading {hub['assets_repo']}/{fname} -> {processed}")
        hf_hub_download(repo_id=hub["assets_repo"], repo_type="dataset", filename=fname, local_dir=str(processed))

    # Cache the BGE retriever weights too, so the demo starts without further downloads
    from sentence_transformers import SentenceTransformer

    SentenceTransformer(cfg["retrieval"]["dense_model"], device="cpu")
    print("All assets ready.")


if __name__ == "__main__":
    main()
