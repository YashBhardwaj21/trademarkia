"""
app/clustering.py
─────────────────────────────────────────────────────────────────────────────
Runtime cluster-membership inference.

Uses 384-dim centroids (NOT UMAP.transform) so query latency is < 1 ms.
See DESIGN.md §7 for the rationale.

Third-party imports needed:
    pip install numpy==1.26.4 joblib==1.4.2
"""

import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class ClusteringModule:
    """
    Assigns a query embedding to clusters using pre-trained FCM centroids
    in the original 384-dim embedding space.

    This avoids calling UMAP.transform() at query time (100–200 ms on CPU).
    Instead we dot-product the L2-normed query against K L2-normed centroids
    — effectively cosine similarity — which runs in < 1 ms.
    """

    def __init__(self, data_dir: str | Path) -> None:
        data_dir = Path(data_dir)

        centroids_path = data_dir / "fcm_centroids_384.npy"
        config_path    = data_dir / "fcm_config.json"

        if not centroids_path.exists():
            raise FileNotFoundError(f"fcm_centroids_384.npy not found in {data_dir}")
        if not config_path.exists():
            raise FileNotFoundError(f"fcm_config.json not found in {data_dir}")

        self._centroids: np.ndarray = np.load(str(centroids_path))  # (K, 384)

        with config_path.open() as f:
            cfg = json.load(f)

        self.K: int   = int(cfg["K"])
        self.m: float = float(cfg["m"])

        assert self._centroids.shape[0] == self.K, (
            f"Centroid count {self._centroids.shape[0]} != K={self.K}"
        )

        log.info(
            "ClusteringModule loaded: K=%d  centroids shape=%s",
            self.K, self._centroids.shape,
        )

    # ── Membership computation ─────────────────────────────────────────────

    def get_memberships(self, embedding: np.ndarray) -> np.ndarray:
        """
        Compute FCM membership vector for a single query embedding.

        Parameters
        ----------
        embedding : (384,) float32, L2-normalised

        Returns
        -------
        np.ndarray of shape (K,), sums to 1.0
        """
        q = embedding.reshape(1, -1).astype(np.float32)  # (1, 384)

        # Cosine similarities to each centroid — shape (K,)
        # Both query and centroids are L2-normed, so dot product = cosine sim
        sims = (self._centroids @ q.T).squeeze()          # (K,)

        # Convert cosine similarity to distance² (for FCM formula)
        # dist² = 2 - 2*cosine_sim  (for unit vectors)
        dists_sq = np.maximum(2.0 - 2.0 * sims, 0.0)     # numerical floor

        # FCM membership formula: u_c = 1 / Σ_k (d_c / d_k)^(2/(m-1))
        exp = 2.0 / (self.m - 1.0)

        # Handle exact centroid match (dist = 0)
        exact = dists_sq == 0.0
        if exact.any():
            U = np.zeros(self.K, dtype=np.float32)
            U[exact] = 1.0 / exact.sum()
            return U

        ratios = dists_sq[:, None] / (dists_sq[None, :] + 1e-300)  # (K, K)
        U = 1.0 / (ratios ** exp).sum(axis=1)

        # Numerical safety — ensure sums to 1
        total = U.sum()
        if total > 0:
            U /= total

        return U.astype(np.float32)

    def dominant_cluster(self, memberships: np.ndarray) -> int:
        """Return the index of the cluster with highest membership."""
        return int(np.argmax(memberships))
