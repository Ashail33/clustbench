import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from clustbench.algorithms.base import ALGO_REGISTRY


@pytest.fixture(params=["adaptive_graph", "trimmed_lmm", "tangent_graph", "tangent_graph_v2"])
def model(request):
    return ALGO_REGISTRY[request.param]


def test_foreground_and_noise(model):
    rng = np.random.default_rng(133)
    X = np.vstack((rng.normal(-3, .1, (60, 4)), rng.normal(3, .1, (60, 4)),
                   rng.uniform(-20, 20, (20, 4))))
    y = np.repeat([0, 1, -1], [60, 60, 20])
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    original = X.copy()
    result = model().fit_predict(X, k=2)
    assert result.extra["noise_count"] == 20
    assert np.array_equal(result.labels == -1, y == -1)
    assert adjusted_rand_score(y, result.labels) == 1
    assert np.array_equal(X, original)
    assert np.array_equal(result.labels, model().fit_predict(X, k=2).labels)
    fixed = model(detect_noise=False).fit_predict(X, k=2)
    assert set(fixed.labels) == {0, 1}


def test_tiny_and_duplicate_inputs(model):
    assert set(model().fit_predict([[0], [1]], k=2).labels) == {0, 1}
    assert not model().fit_predict(np.ones((50, 2)), k=1).labels.any()
    with pytest.raises(ValueError, match="distinct"):
        model().fit_predict(np.ones((50, 2)), k=2)
    for k in (0, None, True, 3, 1.5):
        with pytest.raises(ValueError, match="k must"):
            model().fit_predict([[1], [2]], k=k)
    with pytest.raises(ValueError):
        model().fit_predict([[np.nan], [1]], k=1)


def test_geometry_dispatch():
    rng = np.random.default_rng(34)
    for shape, k, method in [((100, 2), 2, "mcg_cf"), ((30, 12), 2, "louvain_knn"),
                             ((120, 4), 3, "lmm"), ((120, 4), 2, "gmm")]:
        X = rng.normal(size=shape)
        if method == "gmm":
            X[:, 0] *= 20
        result = ALGO_REGISTRY["adaptive_graph"]().fit_predict(X, k=k)
        assert result.extra["method"] == method
        assert len(np.unique(result.labels)) == k


def test_tangent_forest_keeps_parallel_curves_separate():
    x = np.linspace(-2, 2, 150)
    curve = np.column_stack((x, np.sin(2 * x)))
    X = np.vstack([curve, curve + [0, .22]])
    expected = np.repeat([0, 1], len(x))
    result = ALGO_REGISTRY["tangent_graph"]().fit_predict(X, k=2)
    assert result.extra["method"] == "tangent_forest"
    assert adjusted_rand_score(expected, result.labels) == 1


def test_tangent_forest_falls_back_when_too_fragmented():
    from clustbench.algorithms.adaptive_graph import _curve_partition

    rng = np.random.default_rng(42)
    X = np.repeat([[0, 0], [1, 0], [0, 1]], 30, axis=0) + rng.normal(0, .01, (90, 2))
    assert _curve_partition(X, 2) is None
    result = ALGO_REGISTRY["tangent_graph"]().fit_predict(X, k=2)
    assert len(np.unique(result.labels)) == 2


def test_nearly_linear_data_uses_micro_clusters():
    x = np.linspace(-2, 2, 150)
    curve = np.column_stack((x, np.sin(x)))
    X = np.vstack([curve, curve + [0, .22]])
    result = ALGO_REGISTRY["tangent_graph"]().fit_predict(X, k=2)
    assert result.extra["method"] == "mcg_cf"


def test_pilot_report_matches_paired_scores():
    from pathlib import Path

    import pandas as pd

    root = Path(__file__).resolve().parents[1] / "docs" / "reports"
    lines = (root / "adaptive_graph.md").read_text().splitlines()
    table = {}
    for line in lines:
        cells = [cell.strip(" *") for cell in line.strip("|").split("|")]
        if len(cells) == 5 and cells[1].startswith("0."):
            name = cells[0].lower().replace(" ", "_")
            table["learned_router_v4" if name == "router_v4" else name] = cells[1:]
    assert len(table) == 10
    for col, (split, tasks) in enumerate([
        ("development", 140), ("unseen", 35), ("validation", 40), ("confirmation", 30)
    ]):
        df = pd.read_csv(root / f"adaptive_{split}.csv", dtype={"config": str})
        paired = df.pivot(index=["family", "config", "seed"], columns="algorithm", values="ari")
        assert paired.shape == (tasks, 10)
        assert np.isfinite(paired.values).all()
        assert set(paired.columns) == set(table)
        for name, score in paired.mean().items():
            assert f"{score:.4f}" == table[name][col]
