"""
app/embedder.py
─────────────────────────────────────────────────────────────────────────────
Phase 2 — Sentence-transformer wrapper

Sub-phase 2a: Class skeleton + __init__

Third-party imports needed (install before running, not before writing):
    pip install sentence-transformers==2.7.0 numpy==1.26.4
"""

import logging

import numpy as np
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)

EMBEDDING_DIM = 384


class Embedder:
    """
    Thin wrapper around SentenceTransformer.

    Always returns L2-normalised float32 vectors so that cosine similarity
    at query time is a simple dot product (no division needed).
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        log.info("Loading sentence-transformer model: %s", model_name)
        self._model = SentenceTransformer(model_name)
        self._model_name = model_name
        log.info("Model loaded.")
