"""e-means: mini-batch k-means with moving-average centroids and centroid revival.

After Bessa et al., "e-means: outperforming k-means (in one-tenth the epochs)",
arXiv:2611.09501. This is a NumPy re-implementation of the described update, not
the authors' code.

* **Update.** Each centroid keeps a running sum and count. A batch moves both by
  a step size that follows a cosine schedule from ``alpha_max`` to about 0.
* **Revival.** Every ``revive_every`` batches, centroids whose count is below
  ``dead_frac`` of the mean are replaced by splitting the busiest ones.
* **Closing mean.** With two or more epochs, each centroid ends as the plain mean
  of the points assigned to it in the last epoch.

The paper sets batch size and step size from fitted scaling laws. The defaults
here (batch ``n / 200`` clipped to 256-4,096, ``alpha_max = min(0.5, 0.5 b / k)``)
come from this project's own sweeps instead, so results describe this
implementation rather than the published recipe.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import Algorithm, AlgoResult, register


def _assign(X: np.ndarray, C: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Exact nearest centroid, in chunks so memory stays bounded."""
    out = np.empty(len(X), dtype=np.int64)
    c2 = (C * C).sum(1)[None]
    for s in range(0, len(X), chunk):
        A = X[s:s + chunk]
        out[s:s + chunk] = np.maximum((A * A).sum(1)[:, None] - 2 * A @ C.T + c2, 0).argmin(1)
    return out


def _fit(X, k, epochs, batch_size, alpha_max, revive_every, dead_frac, seed):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    b = min(n, int(batch_size or max(256, min(4096, n // 200))))
    per_epoch = int(np.ceil(n / b))
    total = max(1, int(round(epochs * per_epoch)))
    if alpha_max is None:
        alpha_max = min(0.5, 0.5 * b / k)
    C = X[rng.choice(n, k, replace=False)].copy()
    S, N = C.copy(), np.ones(k)
    last_sum, last_count = np.zeros((k, d)), np.zeros(k)
    order = rng.permutation(n)
    for t in range(total):
        pos = (t % per_epoch) * b
        if pos == 0 and t > 0:
            order = rng.permutation(n)
        batch = X[order[pos:pos + b]]
        labels = _assign(batch, C)
        a = alpha_max * 0.5 * (1 + np.cos(np.pi * t / total)) + 1e-4
        count = np.bincount(labels, minlength=k).astype(np.float64)
        sums = np.zeros((k, d))
        np.add.at(sums, labels, batch)
        S = (1 - a) * S + a * sums
        N = (1 - a) * N + a * count
        C = S / np.maximum(N, 1e-12)[:, None]
        if t >= total - per_epoch:
            last_sum += sums
            last_count += count
        if (t + 1) % revive_every == 0:
            dead = np.where(N < dead_frac * N.mean())[0]
            if len(dead):
                donors = np.argsort(-N)[:len(dead)]
                spread = np.sqrt(np.maximum(((batch - C[labels]) ** 2).mean(0), 1e-12))
                for j, donor in zip(dead, donors):
                    S[j], N[j] = S[donor] / 2, N[donor] / 2
                    S[donor] /= 2
                    N[donor] /= 2
                    C[donor] = S[donor] / N[donor]
                    C[j] = C[donor] + 0.01 * spread * rng.standard_normal(d)
                    S[j] = C[j] * N[j]
    if epochs >= 2:
        keep = last_count > 0
        C[keep] = last_sum[keep] / last_count[keep][:, None]
    labels = _assign(X, C)
    return labels, float(((X - C[labels]) ** 2).sum())


@register
class E_means(Algorithm):
    """Keeps the lowest-inertia fit of ``n_init`` restarts."""

    def __init__(self, epochs: float = 3.0, batch_size: Optional[int] = None,
                 alpha_max: Optional[float] = None, revive_every: int = 5,
                 dead_frac: float = 0.01, n_init: int = 3, random_state: int = 0, **kwargs):
        self.name = "e_means"
        self.epochs = epochs
        self.batch_size = batch_size
        self.alpha_max = alpha_max
        self.revive_every = revive_every
        self.dead_frac = dead_frac
        self.n_init = n_init
        self.random_state = random_state

    def fit_predict(self, X: np.ndarray, k: Optional[int] = None) -> AlgoResult:
        assert k is not None, "k required"
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = min(int(k), len(X))
        fits = [_fit(X, k, self.epochs, self.batch_size, self.alpha_max, self.revive_every,
                     self.dead_frac, self.random_state + r) for r in range(self.n_init)]
        labels, inertia = min(fits, key=lambda fit: fit[1])
        return AlgoResult(labels=labels, extra={"inertia": inertia})
