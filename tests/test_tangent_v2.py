"""Regression cases for the geometry gates, using no UCI downloads."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from clustbench.algorithms.base import ALGO_REGISTRY


@pytest.mark.parametrize("direction", [-1, 1])
def test_winding_is_independent_of_orientation_and_units(direction):
    rng = np.random.default_rng(108)
    y = np.repeat([0, 1], 250)
    t = rng.uniform(size=len(y))
    angle = direction * 3 * np.pi * t + np.pi*y + 1
    X = (.25 + t[:, None]) * np.column_stack((np.cos(angle), np.sin(angle)))
    X += rng.normal(0, .025, X.shape)
    perm = rng.permutation(len(y))
    result = ALGO_REGISTRY["tangent_graph_v2"]().fit_predict(X[perm] * 8 + [14, -2], k=2)
    assert result.extra["method"] == "winding"
    assert adjusted_rand_score(y[perm], result.labels) > .97


@pytest.mark.parametrize("scales", [(1., 1.), (.4, 1.4)])
def test_cloud_gate(scales):
    rng = np.random.default_rng(291)
    y = np.repeat([0, 1], 300)
    X = rng.normal(size=(len(y), 2)) * np.array(scales)[y, None] + 3*y[:, None]
    result = ALGO_REGISTRY["tangent_graph_v2"]().fit_predict(X, k=2)
    assert result.extra["method"].startswith("gaussian_")
    assert adjusted_rand_score(y, result.labels) > .85


def test_bent_tracks_still_use_forest():
    t = np.linspace(-2, 2, 180)
    curve = np.column_stack((t, np.abs(t)))
    X = np.vstack([curve, curve + [0, .8]])
    result = ALGO_REGISTRY["tangent_graph_v2"]().fit_predict(X, k=2)
    assert result.extra["method"] == "tangent_forest"
    assert adjusted_rand_score(np.repeat([0, 1], len(t)), result.labels) == 1


def test_tangent_archive_coverage_and_scores():
    path = Path(__file__).resolve().parents[1] / "docs/reports/tangent_v2.csv"
    scores = pd.read_csv(path, dtype={"config": str})
    for suite, count in dict(uci=10, challenge=30, targets=30, stress=40, demo=140, ood=35).items():
        df = scores[scores.suite == suite]
        table = df.pivot(index=["family", "config", "seed"], columns="algorithm", values="ari")
        assert table.shape == (count, 6 if suite in ("uci", "challenge") else 2)
        assert np.isfinite(table.values).all()
        if suite == "uci":
            assert set(df.family) == {"236", "267", "212", "52", "151"}
            assert set(df.config) == {"standard", "pca2"}
        if suite in ("demo", "ood"):
            np.testing.assert_allclose(table.tangent_graph_v2, table.tangent_graph)
