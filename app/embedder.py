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

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """
        Embed a list of strings.

        Returns
        -------
        np.ndarray of shape (N, 384), dtype float32, L2-normalised.
        Empty strings are returned as zero vectors with a warning.
        """
        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        # Warn on empty inputs; replace with a single space so the model
        # always gets a non-empty string
        processed = []
        empty_indices = []
        for i, t in enumerate(texts):
            if not t.strip():
                log.warning("Empty text at index %d — returning zero vector.", i)
                empty_indices.append(i)
                processed.append(" ")
            else:
                processed.append(t)

        vecs = self._model.encode(
            processed,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        # Zero out originally-empty slots
        for i in empty_indices:
            vecs[i] = 0.0

        return vecs

    def embed_single(self, text: str) -> np.ndarray:
        """
        Convenience wrapper for single query strings.

        Returns
        -------
        np.ndarray of shape (384,), dtype float32, L2-normalised.
        """
        if not text.strip():
            log.warning("embed_single called with empty text — returning zero vector.")
            return np.zeros(EMBEDDING_DIM, dtype=np.float32)

        vec = self._model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        return vec
