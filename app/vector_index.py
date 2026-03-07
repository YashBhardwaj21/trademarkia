"""
app/vector_index.py
─────────────────────────────────────────────────────────────────────────────
Custom flat vector index backed by NumPy memory-mapped arrays.

No FAISS. No HNSW. Pure NumPy dot-product search.

At N=18,000 and d=384 this completes in ~5–15 ms per query on CPU —
well within acceptable latency.  HNSW is only warranted at N > 1,000,000.

Third-party imports needed:
    pip install numpy==1.26.4
"""

import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class FlatVectorIndex:
    """
    Exact cosine-similarity search over a pre-built NumPy embedding matrix.

    Embeddings must be L2-normalised at build time (done by embed_and_index.py)
    so that cosine similarity = dot product — no extra division needed at
    query time.
    """

    def __init__(self, data_dir: str | Path) -> None:
        data_dir = Path(data_dir)

        emb_path  = data_dir / "embeddings.npy"
        meta_path = data_dir / "metadata.json"

        if not emb_path.exists():
            raise FileNotFoundError(f"embeddings.npy not found in {data_dir}")
        if not meta_path.exists():
            raise FileNotFoundError(f"metadata.json not found in {data_dir}")

        # mmap_mode='r': lazy load — only the queried rows are paged into RAM.
        # At 18k × 384 × 4 bytes ≈ 27 MB this is fine, but it's the correct
        # production pattern for larger indices.
        self._embeddings: np.ndarray = np.load(str(emb_path), mmap_mode="r")

        with meta_path.open(encoding="utf-8") as f:
            self._metadata: list[dict] = json.load(f)

        assert len(self._metadata) == self._embeddings.shape[0], (
            f"Metadata length {len(self._metadata)} != "
            f"embeddings rows {self._embeddings.shape[0]}"
        )

        # Load clean_docs.json for text snippet retrieval
        docs_path = data_dir / "clean_docs.json"
        self._texts: list[str] | None = None
        if docs_path.exists():
            with docs_path.open(encoding="utf-8") as f:
                docs = json.load(f)
            self._texts = [d["text"] for d in docs]

        log.info(
            "FlatVectorIndex loaded: %d vectors  dim=%d",
            self._embeddings.shape[0],
            self._embeddings.shape[1],
        )

    def __len__(self) -> int:
        return self._embeddings.shape[0]

    # ── Query ─────────────────────────────────────────────────────────────

    def query(
        self,
        vec: np.ndarray,
        top_k: int = 10,
    ) -> list[dict]:
        """
        Return top-K most similar documents by cosine similarity.

        Parameters
        ----------
        vec   : (384,) float32, L2-normalised query vector
        top_k : number of results to return

        Returns
        -------
        List of dicts: [{doc_id, score, text_snippet, category}]
        sorted by score descending.
        """
        # Ensure vec is 2-D for matmul: (1, 384)
        q = vec.reshape(1, -1).astype(np.float32)

        # Cosine similarity = dot product (both L2-normed)
        # Shape: (N,)
        scores: np.ndarray = (self._embeddings @ q.T).squeeze()

        # O(N) top-K selection — much faster than full argsort for large N
        k = min(top_k, len(scores))
        top_indices = np.argpartition(scores, -k)[-k:]

        # Sort the short top-K list by score descending
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results = []
        for idx in top_indices:
            meta = self._metadata[idx]
            snippet = ""
            if self._texts is not None:
                text = self._texts[idx]
                snippet = text[:300] + ("…" if len(text) > 300 else "")
            results.append({
                "doc_id":       meta["id"],
                "score":        float(round(float(scores[idx]), 4)),
                "text_snippet": snippet,
                "category":     meta["category"],
            })

        return results
