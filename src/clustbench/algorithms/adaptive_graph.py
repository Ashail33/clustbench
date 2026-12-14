"""Experimental, training-free selectors for small and medium clustering tasks.

k counts foreground groups. A pronounced gap in local radii can also
produce a noise label (-1). No dataset identity or benchmark scores enter
the fit. Thresholds were developed on the paper demo grid.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_array

from .base import ALGO_REGISTRY, AlgoResult, Algorithm, register


def _foreground(X, k):
    """Split at a large jump in the upper half of sorted tenth-neighbour radii."""
    n = len(X)
    keep = np.ones(n, dtype=bool)
    if n < 40:
        return keep
    distances, _ = NearestNeighbors(n_neighbors=10).fit(X).kneighbors()
    radii = distances[:, -1]
    ordered = np.sort(radii)
    # Leave at least 5% in the tail and enough points to fit the core.
    cuts = np.arange(max(n // 2, 4 * k), int(0.95 * n) + 1)
    if not cuts.size or ordered[n // 2 - 1] == 0:
        return keep
    split = cuts[np.argmax(ordered[cuts] / ordered[cuts - 1])]
    if ordered[split] > max(1.45 * ordered[split - 1], 2 * np.median(radii)):
        keep = radii < ordered[split]
    return keep


@register
class Trimmed_lmm(Algorithm):
    """Fit LMM to the dense core and retain a separate diffuse noise class."""

    name = "trimmed_lmm"

    def __init__(self, *, random_state=42, detect_noise=True):
        self.random_state = random_state
        self.detect_noise = detect_noise

    def _choose(self, X, k):
        return "lmm"

    def fit_predict(self, X, k=None):
        X = check_array(X, dtype=np.float64)
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= len(X):
            raise ValueError("k must be an integer between 1 and n_samples")
        k = int(k)
        keep = _foreground(X, k) if self.detect_noise else np.ones(len(X), dtype=bool)
        core = X[keep]
        distinct = len(np.unique(core, axis=0))
        if distinct < k and not keep.all():
            keep[:] = True
            core = X
            distinct = len(np.unique(core, axis=0))
        if distinct < k:
            raise ValueError("k exceeds the number of distinct samples")
        labels = np.full(len(X), -1, dtype=np.int64)
        if k == 1:
            method = "one_group"
            labels[keep] = 0
        elif len(core) < max(24, 4 * k):
            method = "kmeans"
        else:
            method = self._choose(core, k)
            model = ALGO_REGISTRY[method](random_state=self.random_state)
            labels[keep] = model.fit_predict(core, k=k).labels
            if len(np.unique(labels[keep])) != k or np.any(labels[keep] < 0):
                method = "kmeans"
        if method == "kmeans":
            labels[keep] = KMeans(k, n_init=10, random_state=self.random_state).fit_predict(core)
        return AlgoResult(labels, {"method": method, "noise_count": int((~keep).sum())})


@register
class Adaptive_graph(Trimmed_lmm):
    """Choose a partitioner from dimensionality, sample support and elongation."""

    name = "adaptive_graph"

    def _choose(self, X, k):
        n, d = X.shape
        if n < 4 * d and k == 2:
            return "louvain_knn"
        if d <= 2:
            return "mcg_cf"
        # Require enough samples for a full covariance per component.
        if n > 4 * d * k:
            centered = X - X.mean(axis=0)
            if np.linalg.norm(centered, 2) ** 2 > 0.75 * np.sum(centered**2):
                return "gmm"
        return "lmm"
