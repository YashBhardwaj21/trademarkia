"""
scripts/cluster.py
─────────────────────────────────────────────────────────────────────────────
Phase 3 — UMAP Reduction & Fuzzy C-Means Clustering

Sub-phase 3a: Script skeleton, Argparse, and UMAP reduction.

Third-party imports needed:
    pip install umap-learn==0.5.6 numpy>=2.0,<2.3 joblib==1.4.2

Usage
-----
python scripts/cluster.py --data_dir data/mini --k_min 5 --k_max 20
"""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import umap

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
        description="Run UMAP and pure-NumPy FCM on embeddings.npy."
    )
    p.add_argument(
        "--data_dir",
        required=True,
        help="Directory containing embeddings.npy. Outputs go here.",
    )
    p.add_argument(
        "--umap_dim", type=int, default=15,
        help="Target dimensions for UMAP (default: 15).",
    )
    p.add_argument(
        "--k_min", type=int, default=5,
        help="Minimum K for K-selection scan (default: 5).",
    )
    p.add_argument(
        "--k_max", type=int, default=30,
        help="Maximum K for K-selection scan (default: 30).",
    )
    p.add_argument(
        "--m", type=float, default=2.0,
        help="Fuzziness parameter (default: 2.0).",
    )
    return p.parse_args()


# ── UMAP reduction ────────────────────────────────────────────────────────────

def run_umap(embeddings: np.ndarray, n_components: int) -> tuple[np.ndarray, umap.UMAP]:
    """
    Reduce (N, 384) embeddings to (N, n_components) via UMAP.

    Settings:
      metric='cosine'   — correct for L2-normed sentence embeddings
      n_neighbors=15    — standard local structure size
      min_dist=0.1      — balanced local/global structure
      random_state=42   — deterministic
      n_jobs=1          — deterministic (UMAP parallelism is non-deterministic)
    """
    log.info("Running UMAP: 384 -> %d dimensions...", n_components)
    reducer = umap.UMAP(
        n_components=n_components,
        metric="cosine",
        n_neighbors=15,
        min_dist=0.1,
        random_state=42,
        n_jobs=1,
    )
    reduced = reducer.fit_transform(embeddings).astype(np.float32)
    log.info("UMAP complete. Shape: %s", reduced.shape)
    return reduced, reducer


# ── Fuzzy C-Means (pure NumPy) ────────────────────────────────────────────────

class FuzzyCMeans:
    """
    Fuzzy C-Means clustering implemented from scratch with NumPy.

    No skfuzzy. No sklearn clustering. Pure matrix operations.

    Parameters
    ----------
    n_clusters : int   — K number of clusters
    m          : float — fuzziness parameter (usually 2.0)
    max_iter   : int   — max training iterations
    tol        : float — convergence tolerance on membership changes
    """

    def __init__(
        self,
        n_clusters: int,
        m: float = 2.0,
        max_iter: int = 150,
        tol: float = 1e-4,
    ) -> None:
        self.K = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.tol = tol

        self.centroids: np.ndarray | None = None
        self.U: np.ndarray | None = None          # memberships (N, K)
        self.history: list[float] = []            # objective history

    def _init_centroids_kmeanspp(self, X: np.ndarray) -> np.ndarray:
        """
        K-Means++ initialisation.

        Prevents the degenerate random centroid placement that produces
        near-uniform memberships in high-dimensional FCM.
        """
        N, d = X.shape
        centroids = np.empty((self.K, d), dtype=np.float32)

        # 1. First centroid is random
        idx = np.random.choice(N)
        centroids[0] = X[idx]

        # 2. Iteratively pick remaining centroids probabilistically proportional to distance²
        for i in range(1, self.K):
            # min distance squared to any existing centroid
            dists_sq = np.min([np.sum((X - c)**2, axis=1) for c in centroids[:i]], axis=0)
            probs = dists_sq / dists_sq.sum()
            idx = np.random.choice(N, p=probs)
            centroids[i] = X[idx]

        return centroids

    def _update_memberships(
        self, X: np.ndarray, centroids: np.ndarray
    ) -> np.ndarray:
        """
        Vectorised FCM membership update.

        u[i, c] = 1 / Σ_k ( dist(x_i, v_c) / dist(x_i, v_k) )^(2/(m-1))

        Edge case: if x_i == v_c exactly (dist = 0),
                   set u[i, c] = 1 and all others = 0.
        """
        N = len(X)
        # distances[i, c] = ||x_i - v_c||^2
        dists_sq = np.zeros((N, self.K), dtype=np.float32)
        for c in range(self.K):
            dists_sq[:, c] = np.sum((X - centroids[c]) ** 2, axis=1)

        exp = 2.0 / (self.m - 1.0)
        U = np.zeros((N, self.K), dtype=np.float32)

        # Handle exact matches
        exact_matches = dists_sq == 0.0
        exact_rows = np.any(exact_matches, axis=1)

        U[exact_matches] = 1.0
        
        # For rows with multiple identical centroids (rare, but mathematically possible)
        # normalise them.
        row_sums = U[exact_rows].sum(axis=1, keepdims=True)
        U[exact_rows] = U[exact_rows] / row_sums

        # Normal update for non-exact matches
        normal_rows = ~exact_rows
        if np.any(normal_rows):
            d_sq_normal = dists_sq[normal_rows]  # (M, k)
            
            # ratios[i, c, k] = d[i, c] / d[i, k]
            # Since we just want sum over k, we can do:
            # sum_k (d_c / d_k)^exp = d_c^exp * sum_k (1 / d_k^exp)
            
            d_sq_normal_exp = d_sq_normal ** (exp / 2.0)
            inv_d_sum = np.sum(1.0 / d_sq_normal_exp, axis=1, keepdims=True)
            
            U[normal_rows] = 1.0 / (d_sq_normal_exp * inv_d_sum)

        return U

    def _update_centroids(
        self, X: np.ndarray, U: np.ndarray
    ) -> np.ndarray:
        """
        FCM centroid update.

        v_c = Σ_i u[i,c]^m * x_i  /  Σ_i u[i,c]^m
        """
        Um = U ** self.m                  # (N, K)
        numerator = Um.T @ X              # (K, d)
        denominator = Um.sum(axis=0)[:, None]  # (K, 1)
        return numerator / np.maximum(denominator, 1e-10)

    def _objective(self, X: np.ndarray, U: np.ndarray, centroids: np.ndarray) -> float:
        """FCM objective J_m = Σ_i Σ_c u[i,c]^m * ||x_i - v_c||²"""
        Um = U ** self.m
        dists_sq = np.array([np.sum((X - c)**2, axis=1) for c in centroids]).T  # (N, K)
        return float(np.sum(Um * dists_sq))

    def fit(self, X: np.ndarray) -> None:
        self.centroids = self._init_centroids_kmeanspp(X)
        self.U = self._update_memberships(X, self.centroids)

        for i in range(self.max_iter):
            old_U = self.U.copy()

            self.centroids = self._update_centroids(X, self.U)
            self.U = self._update_memberships(X, self.centroids)
            
            obj = self._objective(X, self.U, self.centroids)
            self.history.append(obj)

            diff = np.linalg.norm(self.U - old_U)
            if diff < self.tol:
                # log.debug("FCM converged at iteration %d (diff=%.5f)", i, diff)
                break

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return membership matrix U of shape (len(X), K)."""
        assert self.centroids is not None, "Model not fitted"
        return self._update_memberships(X, self.centroids)


# ── Cluster Validity & K-Selection ────────────────────────────────────────────

def partition_coefficient(U: np.ndarray) -> float:
    """PC: Higher is better (less fuziness globally)."""
    return float(np.mean(np.sum(U ** 2, axis=1)))


def partition_entropy(U: np.ndarray) -> float:
    """PE: Lower is better (less uncertainty globally)."""
    U_safe = np.clip(U, 1e-10, 1.0)
    return float(-np.mean(np.sum(U * np.log(U_safe), axis=1)))


def xie_beni(X: np.ndarray, U: np.ndarray, centroids: np.ndarray, m: float) -> float:
    """
    Xie-Beni (XB) Index: Lower is better.
    Ratio of total fuzzy variance to minimum cluster separation.
    Penalizes both high variance (loose clusters) and low separation (close centroids).
    """
    # 1. Numerator: Fuzzy compactness
    Um = U ** m
    dists_sq = np.array([np.sum((X - c)**2, axis=1) for c in centroids]).T
    numerator = np.sum(Um * dists_sq)

    # 2. Denominator: Minimum separation between centroids
    K = len(centroids)
    min_dist_sq = np.inf
    for i in range(K):
        for j in range(i + 1, K):
            d = np.sum((centroids[i] - centroids[j]) ** 2)
            if d < min_dist_sq:
                min_dist_sq = d
                
    if min_dist_sq == 0:
        return float('inf')

    N = len(X)
    denominator = N * min_dist_sq

    return float(numerator / denominator)


def select_best_k(
    X: np.ndarray, 
    k_min: int, 
    k_max: int, 
    m: float
) -> tuple[FuzzyCMeans, int]:
    """
    Scan K in [k_min, k_max].
    Returns the FCM model that minimised the Xie-Beni index.
    """
    log.info("Scanning K from %d to %d...", k_min, k_max)
    best_xb = float('inf')
    best_model = None
    best_k = k_min

    # Track metrics for logging
    for k in range(k_min, k_max + 1):
        fcm = FuzzyCMeans(n_clusters=k, m=m)
        fcm.fit(X)
        
        xb = xie_beni(X, fcm.U, fcm.centroids, m)
        pc = partition_coefficient(fcm.U)
        
        log.info("  K=%2d | XB=%.3f | PC=%.3f", k, xb, pc)
        
        if xb < best_xb:
            best_xb = xb
            best_model = fcm
            best_k = k

    log.info("Best K selected: %d (XB=%.3f)", best_k, best_xb)
    return best_model, best_k


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)

    emb_path = data_dir / "embeddings.npy"
    if not emb_path.exists():
        log.error("%s not found. Run Phase 2 first.", emb_path)
        sys.exit(1)

    log.info("Loading embeddings from %s", emb_path)
    embeddings = np.load(str(emb_path))
    log.info("Loaded embeddings: shape %s", embeddings.shape)

    # Sub-phase 3a: UMAP
    reduced_emb, umap_model = run_umap(embeddings, args.umap_dim)
    log.info("Sub-phase 3a complete — UMAP ready.")


if __name__ == "__main__":
    main()
