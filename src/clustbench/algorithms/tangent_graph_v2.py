"""Tangent Graph v2. Detect common winding and compact clouds before cutting a forest."""
import numpy as np
from scipy.optimize import minimize
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from .adaptive_graph import Tangent_graph
from .base import register


def _winding(X, k):
    """Fit equally spaced Archimedean arms via the k-th circular moment.

    Multiplying the phase by k removes the unknown arm index. Both
    handednesses are possible. Require a coherent phase spanning a full
    turn, then recover the nearest arm for each point.
    """
    if len(X) < 100 or k > 6:
        return None
    z = X[:, 0] + 1j * X[:, 1]
    # Bound the cost of the pitch scan. The full sample verifies the fit.
    sample = z if len(z) <= 1500 else z[np.random.default_rng(42).choice(len(z), 1500, replace=False)]
    speeds = np.arange(2, 20.1, 0.25)
    speeds = np.r_[-speeds, speeds]
    angle = np.angle(sample)
    radius = np.abs(sample)
    strength = np.abs(np.exp(1j * k * (angle - speeds[:, None] * radius)).mean(axis=1))
    if strength.max() < 0.24:
        return None

    def phase(points, params):
        x, y, speed = params
        delta = points - complex(x, y)
        return np.angle(delta) - speed * np.abs(delta)

    def loss(params):
        return -abs(np.exp(1j * k * phase(sample, params)).mean())

    speed = speeds[strength.argmax()]
    result = minimize(loss, [0, 0, speed], method="L-BFGS-B",
                      bounds=[(-.4, .4), (-.4, .4), (speed - 1, speed + 1)])
    if not result.success:
        return None
    x, y, speed = result.x
    radius = np.abs(z - complex(x, y))
    if abs(speed) * np.ptp(np.quantile(radius, [.05, .95])) < 2 * np.pi:
        return None
    phi = phase(z, result.x)
    moment = np.exp(1j * k * phi).mean()
    if abs(moment) < 0.45:
        return None
    labels = np.rint((k * phi - np.angle(moment)) / (2 * np.pi)).astype(int) % k
    if np.bincount(labels, minlength=k).min() < len(X) / (4 * k):
        return None
    return labels


def _cloud_partition(X, k, seed):
    """Test support for a mixture against a single full Gaussian."""
    n, d = X.shape
    if n < max(80, 8 * k * d) or d > 8:
        return None
    if d == 2:
        # Thin local neighbourhoods favour the original tangent forest.
        idx = NearestNeighbors(n_neighbors=15).fit(X).kneighbors(return_distance=False)
        patch = X[idx]
        patch -= patch.mean(axis=1, keepdims=True)
        eig = np.linalg.eigvalsh(patch.transpose(0, 2, 1) @ patch)
        if np.median(eig[:, 0] / np.maximum(eig.sum(axis=1), 1e-15)) < .28:
            return None
    null = GaussianMixture(1, random_state=seed).fit(X)
    best = None
    score = null.bic(X) - 10
    for kind in ("spherical", "tied", "full"):
        model = GaussianMixture(k, covariance_type=kind, n_init=4, random_state=seed).fit(X)
        bic = model.bic(X)
        if model.converged_ and bic < score and model.weights_.min() > .1 / k:
            best, score = model, bic
    if best is None:
        return None
    # A bent arm can look like several adjacent Gaussians. If the fit
    # still improves substantially with another component, keep the graph.
    larger = GaussianMixture(k + 1, covariance_type=best.covariance_type,
                             n_init=4, random_state=seed).fit(X)
    if larger.bic(X) < score - 10:
        return None
    if d == 2 and best.covariance_type != "spherical":
        eig = np.linalg.eigvalsh(best.covariances_)
        if np.any(eig[..., -1] > 6 * eig[..., 0]):
            return None
    return best.predict(X), "gaussian_" + best.covariance_type


@register
class Tangent_graph_v2(Tangent_graph):
    """Use a winding model or covariance-selected mixture when supported."""

    name = "tangent_graph_v2"

    def _partition(self, X, k, method):
        # A common scale preserves angles and relative axis lengths.
        Z = X - X.mean(axis=0)
        Z /= max(np.sqrt(np.mean(np.sum(Z * Z, axis=1))), np.finfo(float).tiny)
        if X.shape[1] == 2:
            labels = _winding(Z, k)
            if labels is not None:
                return labels, "winding"
        result = _cloud_partition(Z, k, self.random_state)
        if result is not None:
            return result
        return super()._partition(X, k, method)
