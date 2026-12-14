"""Standard sklearn clustering algorithms wrapped for clustbench.

Each class is a tiny adapter that registers itself in
``ALGO_REGISTRY``. None of these emit a trajectory yet — they're
batch / one-shot from sklearn's perspective. Add explicit instrumentation
(à la ``kmeans.py``) when one of these becomes interesting for the
state-action research.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .base import Algorithm, AlgoResult, register


@register
class Gmm(Algorithm):
    """Gaussian-mixture EM clustering."""

    def __init__(
        self,
        max_iter: int = 100,
        n_init: int = 1,
        covariance_type: str = "full",
        reg_covar: float = 1e-6,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        self.name = "gmm"
        self.max_iter = max_iter
        self.n_init = n_init
        self.covariance_type = covariance_type
        self.reg_covar = float(reg_covar)  # YAML 1.1 reads "1e-4" as a string
        self.random_state = random_state

    def fit_predict(self, X: np.ndarray, k: Optional[int] = None) -> AlgoResult:
        from sklearn.mixture import GaussianMixture

        assert k is not None
        # A full covariance can go singular on small or collinear clusters
        # (e.g. Breast Cancer). Retry with 100x more diagonal regularisation,
        # at most three times, instead of failing the run; record what was
        # used in ``extra["reg_covar_used"]``.
        reg = self.reg_covar
        for attempt in range(4):
            gm = GaussianMixture(
                n_components=k,
                covariance_type=self.covariance_type,
                reg_covar=reg,
                max_iter=self.max_iter,
                n_init=self.n_init,
                random_state=self.random_state,
            )
            try:
                labels = gm.fit_predict(X)
                break
            except ValueError as e:
                if "ill-defined empirical covariance" not in str(e) or attempt == 3:
                    raise
                reg *= 100.0
        return AlgoResult(
            labels=labels.astype(np.int64),
            extra={"bic": float(gm.bic(X)), "converged": bool(gm.converged_), "reg_covar_used": reg},
        )


@register
class Agglomerative(Algorithm):
    """Agglomerative (hierarchical) clustering, Ward linkage by default."""

    def __init__(self, linkage: str = "ward", **kwargs: Any) -> None:
        self.name = "agglomerative"
        self.linkage = linkage

    def fit_predict(self, X: np.ndarray, k: Optional[int] = None) -> AlgoResult:
        from sklearn.cluster import AgglomerativeClustering

        assert k is not None
        ag = AgglomerativeClustering(n_clusters=k, linkage=self.linkage)
        labels = ag.fit_predict(X)
        return AlgoResult(labels=labels.astype(np.int64), extra={"linkage": self.linkage})


@register
class Spectral(Algorithm):
    """Spectral clustering on a nearest-neighbours affinity.

    ``knn="nndescent"`` builds the k-NN affinity with an approximate search
    (see :mod:`clustbench.algorithms._knn`) instead of scikit-learn's exact
    one, and ``eigen_solver`` is passed through (``"amg"`` avoids ARPACK's
    shift-invert cost at large ``n``).
    """

    def __init__(
        self,
        affinity: str = "nearest_neighbors",
        n_neighbors: int = 10,
        random_state: int = 42,
        knn: str = "exact",
        eigen_solver: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.name = "spectral"
        self.affinity = affinity
        self.n_neighbors = n_neighbors
        self.random_state = random_state
        if knn not in ("exact", "nndescent"):
            raise ValueError("knn must be 'exact' or 'nndescent'")
        self.knn = knn
        self.eigen_solver = eigen_solver

    def fit_predict(self, X: np.ndarray, k: Optional[int] = None) -> AlgoResult:
        from sklearn.cluster import SpectralClustering

        assert k is not None
        affinity, data = self.affinity, X
        if self.knn != "exact" and self.affinity == "nearest_neighbors":
            from ._knn import knn_graph, warm

            warm()
            A = knn_graph(X, self.n_neighbors, self.knn, random_state=self.random_state)
            affinity, data = "precomputed", 0.5 * (A + A.T)  # as scikit-learn symmetrises
        sc = SpectralClustering(
            n_clusters=k,
            affinity=affinity,
            n_neighbors=self.n_neighbors,
            eigen_solver=self.eigen_solver,
            assign_labels="kmeans",
            random_state=self.random_state,
        )
        labels = sc.fit_predict(data)
        return AlgoResult(labels=labels.astype(np.int64), extra={"knn": self.knn})


@register
class Spectral_fast(Spectral):
    """Spectral clustering on an approximate (NN-descent) k-NN graph with
    scikit-learn's AMG-preconditioned eigensolver (requires pyamg).

    At n = 100k on rings, unpreconditioned LOBPCG does not converge in
    scikit-learn's budget and the clustering collapses (ARI 0.29 in 13.5 s);
    with AMG it converges (ARI 1.00 in 5.1 s).
    """

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("knn", "nndescent")
        kwargs.setdefault("eigen_solver", "amg")
        super().__init__(**kwargs)
        self.name = "spectral_fast"


def _fit_meanshift(X, bandwidth, bin_seeding):
    """Retry empty grid seeds with observation seeds at the same bandwidth."""
    from sklearn.cluster import MeanShift

    try:
        labels = MeanShift(bandwidth=bandwidth, bin_seeding=bin_seeding).fit_predict(X)
        return labels, False
    except ValueError as exc:
        if not bin_seeding or "No point was within bandwidth" not in str(exc):
            raise
    return MeanShift(bandwidth=bandwidth, bin_seeding=False).fit_predict(X), True


@register
class Meanshift(Algorithm):
    """Mean-shift clustering. Bandwidth is estimated if not provided."""

    def __init__(self, bandwidth: Optional[float] = None, bin_seeding: bool = True, **kwargs: Any) -> None:
        self.name = "meanshift"
        self.bandwidth = bandwidth
        self.bin_seeding = bin_seeding

    def fit_predict(self, X: np.ndarray, k: Optional[int] = None) -> AlgoResult:
        from sklearn.cluster import estimate_bandwidth

        bw = self.bandwidth or estimate_bandwidth(X, quantile=0.2, n_samples=min(500, len(X)))
        if bw <= 0:
            bw = 1.0
        labels, retried = _fit_meanshift(X, bw, self.bin_seeding)
        return AlgoResult(labels=labels.astype(np.int64), extra={"bandwidth": float(bw), "seed_retry": retried})


@register
class Optics(Algorithm):
    """OPTICS density-based clustering. ``k`` is ignored."""

    def __init__(self, min_samples: int = 5, xi: float = 0.05, **kwargs: Any) -> None:
        self.name = "optics"
        self.min_samples = min_samples
        self.xi = xi

    def fit_predict(self, X: np.ndarray, k: Optional[int] = None) -> AlgoResult:
        from sklearn.cluster import OPTICS

        op = OPTICS(min_samples=self.min_samples, xi=self.xi, n_jobs=-1)
        labels = op.fit_predict(X)
        return AlgoResult(labels=labels.astype(np.int64), extra={})
