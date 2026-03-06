"""
scripts/embed_and_index.py
─────────────────────────────────────────────────────────────────────────────
Phase 2 — Embedding + Vector Index Build

Sub-phase 2d: Embedding Execution
  - Use app.embedder.Embedder to encode documents.
  - Save embeddings.npy
  - Save metadata.json (id + category)

Reads:   <data_dir>/clean_docs.json
Writes:  <data_dir>/embeddings.npy   — (N, 384) float32, L2-normalised
         <data_dir>/metadata.json    — list of {id, category} in index order

Third-party imports needed:
    pip install sentence-transformers==2.7.0 numpy>=2.0,<2.3 tqdm==4.66.4

Usage
-----
python scripts/embed_and_index.py --data_dir data/full
python scripts/embed_and_index.py --data_dir data/mini
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

# Adjust sys.path so we can import app modules when running as a script
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from app.embedder import Embedder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)


# ── Argparse ──────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Embed clean_docs.json and build a flat NumPy vector index."
    )
    p.add_argument(
        "--data_dir",
        required=True,
        help="Directory containing clean_docs.json. Outputs written here.",
    )
    p.add_argument(
        "--model",
        default="all-MiniLM-L6-v2",
        help="Sentence-transformer model name.",
    )
    p.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Embedding batch size.",
    )
    return p.parse_args()


# ── Data loading ──────────────────────────────────────────────────────────────

def load_clean_docs(data_dir: Path) -> list[dict]:
    path = data_dir / "clean_docs.json"
    if not path.exists():
        log.error("clean_docs.json not found at %s — run preprocess.py first.", path)
        sys.exit(1)
        
    with path.open(encoding="utf-8") as f:
        docs = json.load(f)
        
    log.info("Loaded %d documents from %s", len(docs), path)
    return docs


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed_texts(
    texts: list[str],
    model_name: str,
    batch_size: int,
) -> np.ndarray:
    """
    Returns (N, 384) float32 array of L2-normalised embeddings.
    Relies on app.embedder.Embedder to ensure normalisation happens at BUILD time.
    """
    log.info("Setting up Embedder(%s)", model_name)
    embedder = Embedder(model_name=model_name)

    log.info("Embedding %d texts (batch_size=%d)…", len(texts), batch_size)
    embeddings = embedder.embed(texts, batch_size=batch_size)
    
    log.info("Embeddings shape: %s  dtype: %s", embeddings.shape, embeddings.dtype)
    return embeddings


# ── Save artefacts ────────────────────────────────────────────────────────────

def save_embeddings(embeddings: np.ndarray, data_dir: Path) -> None:
    path = data_dir / "embeddings.npy"
    np.save(path, embeddings)
    size_mb = path.stat().st_size / 1_048_576
    log.info("Saved embeddings: %s  (%.1f MB)", path, size_mb)


def save_metadata(docs: list[dict], data_dir: Path) -> None:
    """
    Save a slim metadata list — id and category only.
    Index position in the list == row index in embeddings.npy.
    """
    meta = [{"id": d["id"], "category": d["category"]} for d in docs]
    path = data_dir / "metadata.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log.info("Saved metadata: %s  (%d entries)", path, len(meta))


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    
    if not data_dir.is_dir():
        log.error("--data_dir not found: %s", data_dir)
        sys.exit(1)

    docs = load_clean_docs(data_dir)
    texts = [d["text"] for d in docs]

    # Sub-phase 2d — embed and save
    embeddings = embed_texts(texts, args.model, args.batch_size)

    save_embeddings(embeddings, data_dir)
    save_metadata(docs, data_dir)

    log.info("Phase 2 complete. ✓")


if __name__ == "__main__":
    main()
