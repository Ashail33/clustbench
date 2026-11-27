"""LMM with a closed-form cosine basis instead of Laplacian eigenvectors.

On a manifold that is essentially a curve, the bottom eigenvectors of the k-NN graph Laplacian are cosine modes
along the curve: cos(pi j s) in the arc-length coordinate s (round 18 in docs/ALGORITHM_ANALYSIS.md: LMM's third
eigenvector on the Swiss roll matches cos(3 pi s)). ``lmm_cosine`` writes that basis down directly:

1. Build the same k-NN graph as LMM.
2. In each connected component, run Dijkstra from an arbitrary node, take the farthest node ``a`` (one end of the
   manifold), and run Dijkstra again from ``a``; the geodesic distance from ``a`` is the coordinate.
3. Rank-transform it to ``t`` in [0, 1] within the component, so density is uniform and the Laplacian's eigenvectors
   on this line are exactly ``cos(pi j t)``.
4. The basis is one indicator column per component (what the Laplacian's null space holds on a disconnected graph)
   followed by ``cos(pi j t)``, j = 1, 2, ..., up to the same number of columns LMM would use; LMM's EM is unchanged.

Two graph searches replace the eigensolver, so the cost after the k-NN graph is O(n k log n).
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.stats import rankdata

from ._knn import knn_graph
from .base import register
from .lmm import Lmm


@register
class Lmm_cosine(Lmm):
    """LMM whose basis is cos(pi j t) along a geodesic coordinate t, with no eigensolver."""

    def __init__(self, n_landmarks_geo: int = 1, cols_per_k: float = 1.0, mode: str = "cosine",
                 curve_threshold: float = 0.045, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if mode not in ("cosine", "auto"):
            raise ValueError("mode must be 'cosine' or 'auto'")
        self.name = "lmm_cosine"
        self.n_landmarks_geo = int(n_landmarks_geo)
        self.cols_per_k = float(cols_per_k)
        self.mode = mode
        self.curve_threshold = float(curve_threshold)
        self.curve_score_: float | None = None

    def _curve_score(self, G: sp.csr_matrix, comp: np.ndarray, rng: np.random.Generator) -> float:
        """Path excess of the largest component: with ends a and b, (d(a,x) + d(x,b) - d(a,b)) / d(a,b) is ~0 for every
        point x on a curve and large on side branches or across wide blobs. Returns its 75th percentile."""
        idx = np.where(comp == np.argmax(np.bincount(comp)))[0]
        if len(idx) < 10:
            return 0.0
        sub = G[idx][:, idx]
        d0 = dijkstra(sub, directed=False, indices=int(rng.integers(len(idx))))
        a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
        da = dijkstra(sub, directed=False, indices=a)
        b = int(np.argmax(np.where(np.isfinite(da), da, -1)))
        db = dijkstra(sub, directed=False, indices=b)
        ex = (da + db - da[b]) / max(da[b], 1e-12)
        return float(np.percentile(ex[np.isfinite(ex)], 75))

    def _coordinates(self, G: sp.csr_matrix, idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Rank-normalised geodesic distances from ``n_landmarks_geo`` spread-out landmarks in component ``idx``.

        The first landmark is one end of the component (farthest from a random node); each next one is the node
        farthest from all landmarks so far (farthest-point sampling on the graph)."""
        L = self.n_landmarks_geo
        if len(idx) == 1:
            return np.zeros((1, L))
        sub = G[idx][:, idx]
        d0 = dijkstra(sub, directed=False, indices=int(rng.integers(len(idx))))
        land = [int(np.argmax(np.where(np.isfinite(d0), d0, -1)))]
        out, mind = [], np.full(len(idx), np.inf)
        for _ in range(L):
            d = dijkstra(sub, directed=False, indices=land[-1])
            d[~np.isfinite(d)] = np.nanmax(np.where(np.isfinite(d), d, np.nan))
            out.append((rankdata(d, method="average") - 0.5) / len(idx))
            mind = np.minimum(mind, d)
            land.append(int(np.argmax(mind)))
        return np.column_stack(out)

    def _build_basis(self, X: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = X.shape[0]
        m = int(min(round(self.cols_per_k * self._resolve_n_eigvecs(self._k_hint)), n - 1))
        knn = knn_graph(X, self._resolve_n_neighbors(n), self.knn, mode="distance", random_state=self.random_state)
        G = knn.maximum(knn.T).tocsr()
        ncomp, comp = connected_components(G, directed=False)
        sizes = np.bincount(comp)
        if self.mode == "auto":                                         # not curve-like: use LMM's eigenvectors
            self.curve_score_ = self._curve_score(G, comp, rng)
            if self.curve_score_ > self.curve_threshold:
                return super()._build_basis(X, rng)
        T = np.zeros((n, self.n_landmarks_geo))
        for c in range(ncomp):
            idx = np.where(comp == c)[0]
            T[idx] = self._coordinates(G, idx, rng)
        # null space: one indicator per component, largest first (tiny components become noise-level columns)
        order = np.argsort(-sizes)
        cols, vals = [], []
        for c in order[:m]:
            cols.append((comp == c).astype(np.float64)); vals.append(0.0)
        j = 1
        while len(cols) < m:                                            # frequency j for every coordinate in turn
            for l in range(T.shape[1]):
                if len(cols) < m:
                    cols.append(np.cos(np.pi * j * T[:, l])); vals.append((np.pi * j / n) ** 2)
            j += 1
        phi = np.column_stack(cols)
        rms = np.sqrt(np.mean(phi ** 2, axis=0)) + 1e-12
        phi = phi / rms[None, :]
        if self.row_normalize:
            phi = phi / np.maximum(np.linalg.norm(phi, axis=1, keepdims=True), 1e-12)
        vals = np.asarray(vals)
        self.n_frequencies = phi.shape[1]
        return vals.reshape(-1, 1), phi, vals

    def _basis_action(self) -> dict:
        return {"type": "cosine_geodesic_basis", "n_eigvecs": int(self.n_frequencies)}
