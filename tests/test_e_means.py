"""e-means: recovers blobs, repeats exactly, and revives starved centroids."""
import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from clustbench.algorithms.base import ALGO_REGISTRY


def test_recovers_blobs_and_is_deterministic():
    X, y = make_blobs(2000, centers=5, n_features=8, cluster_std=0.5, random_state=0)
    a = ALGO_REGISTRY["e_means"]().fit_predict(X, k=5)
    b = ALGO_REGISTRY["e_means"]().fit_predict(X, k=5)
    assert adjusted_rand_score(y, a.labels) > 0.99
    assert np.array_equal(a.labels, b.labels)


def test_close_to_lloyd_at_many_clusters():
    X, _ = make_blobs(20000, centers=200, n_features=16, cluster_std=2.0, random_state=1)
    lloyd = KMeans(200, init="random", n_init=1, max_iter=25, random_state=0).fit(X).inertia_
    ours = ALGO_REGISTRY["e_means"](n_init=1).fit_predict(X, k=200).extra["inertia"]
    assert ours < 1.05 * lloyd


def test_revival_helps_with_many_clusters():
    X, _ = make_blobs(20000, centers=200, n_features=16, cluster_std=0.5, random_state=2)
    on = ALGO_REGISTRY["e_means"](n_init=1).fit_predict(X, k=200).extra["inertia"]
    off = ALGO_REGISTRY["e_means"](n_init=1, dead_frac=0).fit_predict(X, k=200).extra["inertia"]
    assert on < off


@pytest.mark.parametrize("n, k", [(5, 5), (5, 8), (1, 1)])
def test_tiny_inputs(n, k):
    X = np.arange(n * 2, dtype=float).reshape(n, 2)
    labels = ALGO_REGISTRY["e_means"]().fit_predict(X, k=k).labels
    assert labels.shape == (n,) and np.isfinite(labels).all()


def test_requires_k():
    with pytest.raises(AssertionError):
        ALGO_REGISTRY["e_means"]().fit_predict(np.zeros((4, 2)))
