"""Experimental, training-free selectors for small and medium clustering tasks.

k counts foreground groups. A pronounced gap in local radii can also
produce a noise label (-1). No dataset identity or benchmark scores enter
the fit. See docs/reports/adaptive_graph.md for development splits.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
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

    def _partition(self, X, k, method):
        model = ALGO_REGISTRY[method](random_state=self.random_state)
        return model.fit_predict(X, k=k).labels, method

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
            labels[keep], method = self._partition(core, k, method)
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


def _curve_partition(X, k):
    """Cut a tangent-weighted spanning forest without isolating tiny fragments."""
    n = len(X)
    dist, idx = NearestNeighbors(n_neighbors=20).fit(X).kneighbors()
    patch = X[idx[:, :10]]
    patch -= patch.mean(axis=1, keepdims=True)
    _, vectors = np.linalg.eigh(patch.transpose(0, 2, 1) @ patch)
    tangent = vectors[:, :, -1]
    eps = np.finfo(float).eps * max(dist.max(), np.finfo(float).tiny)
    direction = (X[:, None] - X[idx]) / np.maximum(dist[:, :, None], eps)
    # Reject shortcuts across parallel arms. The sign of a local axis is arbitrary.
    a = np.abs((direction * tangent[:, None]).sum(axis=2))
    b = np.abs((direction * tangent[idx]).sum(axis=2))
    cost = np.maximum(dist, eps) * (1 + 3 * (2 - a - b))
    edges = csr_matrix((cost.ravel(), idx.ravel(), np.arange(0, n * 20 + 1, 20)), shape=(n, n))
    tree = minimum_spanning_tree(edges)
    minimum = max(2, n // (3 * k))
    while True:
        count, labels = connected_components(tree, directed=False)
        if count > k or np.bincount(labels).min() < minimum:
            return None
        if count == k:
            return labels
        # Root each tree and count descendants in reverse traversal order.
        # This scores every possible cut in one pass per requested split.
        adj = (tree + tree.T).tocsr()
        parent = np.full(n, -1)
        size = np.ones(n, dtype=int)
        best = None
        for root in range(n):
            if parent[root] >= 0:
                continue
            parent[root] = root
            order = [root]
            for i in order:
                for j in adj.indices[adj.indptr[i]:adj.indptr[i+1]]:
                    if parent[j] < 0:
                        parent[j] = i
                        order.append(j)
            for i in reversed(order[1:]):
                j = parent[i]
                size[j] += size[i]
                if minimum <= size[i] <= len(order) - minimum:
                    weight = adj[i, j]
                    if best is None or weight > best[0]:
                        best = (weight, i, j)
        if best is None:
            return None
        _, i, j = best
        if tree[i, j] == 0:
            i, j = j, i
        tree[i, j] = 0
        tree.eliminate_zeros()


@register
class Tangent_graph(Adaptive_graph):
    """Use local principal directions for planar curves and protect elongated clouds."""

    name = "tangent_graph"

    def _partition(self, X, k, method):
        if X.shape[1] == 2:
            energy = np.linalg.svd(X - X.mean(axis=0), compute_uv=False) ** 2
            if energy[0] < 0.95 * energy.sum():
                labels = _curve_partition(X, k)
                if labels is not None:
                    return labels, "tangent_forest"
        elif 3 <= X.shape[1] <= 10:
            energy = np.linalg.svd(X - X.mean(axis=0), compute_uv=False) ** 2
            if energy[0] < 0.9 * energy.sum() and energy[:2].sum() > 0.95 * energy.sum():
                method = "mcg_cf"
        return super()._partition(X, k, method)
