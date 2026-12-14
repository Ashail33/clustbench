import json
import sys

import numpy as np
import pandas as pd
import pytest

from clustbench import benchmark, metrics, stats
from clustbench.cli import run
from clustbench.training_data import hold_out, load_training_rows, training_cache


def test_io_optional(monkeypatch):
    assert benchmark._io_snapshot(object()) is None
    def denied(self):
        raise benchmark.psutil.AccessDenied()
    monkeypatch.setattr(benchmark.psutil.Process, "io_counters", denied, raising=False)
    result = benchmark.measure_resources(lambda: {"ok": True})
    assert result["ok"] and "read_bytes" not in result


@pytest.mark.parametrize("labels", [np.arange(6), np.zeros(6), np.full(6, -1)])
def test_undefined_metrics_keep_external_scores(labels):
    scores = metrics.bundle_scores(np.arange(6)[:, None], labels, labels)
    assert scores["ari"] == 1
    assert scores["davies_bouldin"] is scores["silhouette"] is scores["dunn"] is None
    json.dumps(scores, allow_nan=False)


def test_sampling_is_repeatable_and_invariant_to_label_names(monkeypatch):
    monkeypatch.setattr(metrics, "DUNN_LIMIT", 15)
    X = np.random.default_rng(42).normal(size=(100, 2))
    labels = np.repeat([0, 1], 50)
    scores = metrics.bundle_scores(X, labels, seed=3)
    assert scores["dunn_approximate"]
    assert scores["dunn"] == metrics.dunn_index(X, 1 - labels, seed=3)
    assert scores["dunn"] == metrics.dunn_index(X, labels, seed=3)


def test_matched_comparisons(tmp_path):
    df = pd.DataFrame([(str(i), a, v) for i in range(6)
                       for a, v in ([("A", 1.), ("B", .9), ("C", .7)] if i < 2 else [("B", .9)])],
                      columns=["dataset_id", "algo", "ari"])
    out = run.write_summary(df, tmp_path)["ari"]
    assert out["n_complete_tasks"] == out["friedman"]["n_tasks"] == 2
    assert out["average_ranks"][1] == {"algo": "B", "rank": 2.}
    assert out["average_ranks"] == benchmark.average_ranks(df, "ari").to_dict("records")
    df.loc[df.algo == "A", "ari"] = np.nan
    assert run.write_summary(df, tmp_path)["ari"]["average_ranks"] == []
    assert stats.task_matrix(df, "ari", algos=["B", "D"]).empty


def test_cli_excludes_sibling_seeds_during_warmup_and_fit(tmp_path, monkeypatch):
    path = tmp_path / "training.json"
    path.write_text(json.dumps([dict(dataset_id=d, seed=i) for d in ("moons", "blobs") for i in (0, 1)]))
    monkeypatch.setenv("CLUSTBENCH_ROUTER_TRAINING", str(path))
    monkeypatch.delenv("CLUSTBENCH_ROUTER_EXCLUDE_DATASETS", raising=False)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "algorithms": [{"name": "lr", "entry": "learned_router"}],
        "datasets": [dict(id=d, n_samples=[30], n_features=[2], k_targets=[2], compactness=[1.])
                     for d in ("moons", "blobs")],
    }))
    seen = []
    @training_cache
    def training():
        return [r["dataset_id"] for r in load_training_rows()]
    monkeypatch.setattr(run, "warm_up", lambda algos: seen.append(training()) if algos else None)
    def fit(*args, **kwargs):
        seen.append(training())
        return [{"algo": "lr", "dataset_id": args[0]}]
    monkeypatch.setattr(run, "run_task", fit)
    monkeypatch.setattr(sys, "argv", ["clustbench", "--config", str(config), "--out", str(tmp_path)])
    run.main()
    assert seen == [["blobs"] * 2] * 2 + [["moons"] * 2] * 2
    assert len(training()) == 4
    with hold_out("moons"):
        assert training() == ["blobs", "blobs"]


def test_real_router_rebuilds_per_fold_and_preserves_task_settings(tmp_path, monkeypatch):
    from clustbench.algorithms.learned_router import _load_training_data

    rows = [dict(dataset_id=d, n_samples=80, n_features=2, k_target=2,
                 compactness=c, outlier_extremity=x, seed=1, algo="kmeans", ari=score)
            for d, score in (("blobs", .8), ("moons", .2))
            for c, x in ((.5, 1.), (1., 1.), (1., 3.))]
    path = tmp_path / "training.json"
    path.write_text(json.dumps(rows))
    monkeypatch.setenv("CLUSTBENCH_ROUTER_TRAINING", str(path))
    monkeypatch.delenv("CLUSTBENCH_ROUTER_EXCLUDE_DATASETS", raising=False)
    for family, expected in (("blobs", .2), ("moons", .8)):
        with hold_out(family):
            _, results, meta = _load_training_data()
            assert meta["n_tasks"] == 3
            assert results == [{"kmeans": expected}] * 3


def test_configuration_blocks_and_missing_roster(tmp_path):
    df = pd.DataFrame([dict(dataset_id=d, seed=seed, algo=a, ari=score)
                       for d in ("moons", "blobs") for seed in range(5)
                       for a, score in (("A", .8), ("B", .4), ("C", .1))])
    out = run.write_summary(df, tmp_path)["ari"]
    assert out["n_complete_tasks"] == 10
    assert out["n_configurations"] == out["friedman"]["n_tasks"] == 2
    missing = run.write_summary(df, tmp_path, algos=list("ABCD"))["ari"]
    assert missing["n_configurations"] == 0 and not missing["average_ranks"]


def test_nested_folds_exclude_both_families(tmp_path, monkeypatch):
    from clustbench.algorithms import _stacking
    from types import SimpleNamespace
    rows = [dict(dataset_id=d, algo="kmeans", ari=.5, k_target=2)
            for d in ("outer", "a", "b", "c")]
    path = tmp_path / "training.json"
    path.write_text(json.dumps(rows))
    monkeypatch.setenv("CLUSTBENCH_ROUTER_TRAINING", str(path))
    monkeypatch.delenv("CLUSTBENCH_ROUTER_EXCLUDE_DATASETS", raising=False)
    monkeypatch.setattr(_stacking, "_regenerate_task",
                        lambda row: (np.array([row["dataset_id"]]), [0, 0, 1]))
    monkeypatch.setattr(_stacking, "_fingerprint_v4", lambda X, k: {"x": ord(X[0])})
    class Probe:
        def fit_predict(self, X, k):
            assert {r["dataset_id"] for r in load_training_rows()} == {"a", "b", "c"} - {X[0]}
            return SimpleNamespace(labels=[0, 0, 1])
    for v in (3, 6):
        monkeypatch.setitem(_stacking.ALGO_REGISTRY, f"learned_router_v{v}", Probe)
    with hold_out("outer"):
        assert _stacking.cross_fit(6, .02)["n_total"] == 3


def test_router_rejects_synthetic_substitution(monkeypatch):
    import warnings
    from clustbench.algorithms.learned_router import _regenerate_task
    def fallback(spec):
        warnings.warn("synthetic fallback")
        return np.ones((5, 2)), np.zeros(5)
    monkeypatch.setitem(benchmark.DATASETS, "iris", fallback)
    with pytest.raises(benchmark.ProvenanceError):
        _regenerate_task(dict(dataset_id="iris", n_samples=5, n_features=2, seed=1, k_target=2))


def test_attempt_status_survives_total_failure_of_one_algorithm(tmp_path, monkeypatch):
    from clustbench.algorithms.base import ALGO_REGISTRY
    class Broken:
        def fit_predict(self, X, k):
            raise RuntimeError("intentional")
    monkeypatch.setitem(ALGO_REGISTRY, "broken", Broken)
    cfg = {"datasets": [dict(id="blobs", n_samples=[40], n_features=[2], k_targets=[2],
                             compactness=[1.])],
           "algorithms": [dict(name="good", entry="kmeans"), dict(name="bad", entry="broken"),
                          dict(name="capped", entry="kmeans", max_n=10)],
           "timing": {"warmup": False}, "require_complete": True}
    config = tmp_path / "cfg.json"
    config.write_text(json.dumps(cfg))
    monkeypatch.setattr(sys, "argv", ["clustbench", "--config", str(config), "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="Incomplete benchmark"):
        run.main()
    attempts = json.loads((tmp_path / "attempts.json").read_text())
    assert [r["status"] for r in attempts] == ["success", "failed", "skipped"]
    assert json.loads((tmp_path / "summary.json").read_text())["ari"]["n_complete_tasks"] == 0


def test_meanshift_grid_failure_on_inverse_pca(tmp_path):
    cfg = benchmark.AlgoCfg(name="meanshift_robust", kind="python", entry="meanshift_robust",
                            params={"trim": .2, "quantile": .2})
    result = benchmark.run_task("inverse_pca", 400, 50, 5, 1., 4, [cfg], tmp_path)
    assert len(result) == 1 and np.isfinite(result[0]["metrics"]["ari"])
    assert result[0]["extra"]["bandwidth"] > 0


@pytest.mark.parametrize("name", ["kmeans", "parallel_kmeans", "kmeans_trimmed"])
def test_terminal_assignment_matches_trajectory_after_iteration_limit(name):
    from clustbench.algorithms.base import ALGO_REGISTRY
    from scipy.spatial.distance import cdist

    X = np.random.default_rng(42).integers(-10, 10, (100, 4))
    model = ALGO_REGISTRY[name](n_init=1, max_iter=1, n_workers=1)
    result = model.fit_predict(X, k=3)
    assert len(result.trajectory) == 2
    for step in result.trajectory:
        D = cdist(X, step.state["centroids"], "sqeuclidean")
        assert step.cost == pytest.approx(D.min(axis=1).sum())
    assert result.extra["inertia"] == result.trajectory[-1].cost
    assert np.array_equal(result.labels, D.argmin(axis=1))
    assert result.trajectory[-1].delta_cost == pytest.approx(step.cost - result.trajectory[0].cost)


def test_recommendation_is_family_balanced_and_risk_sensitive():
    from clustbench.recommend import CANDIDATES, predict
    rows = [((family,), np.array([x]), np.array([score, .45] + [0.] * (len(CANDIDATES) - 2)))
            for family, x, score in (("excluded", 0., 1.), ("A", .1, 1.), ("A", .2, 1.), ("B", .3, 0.))]
    neutral = predict(np.zeros(1), rows, exclude="excluded", risk=0)
    cautious = predict(np.zeros(1), rows, exclude="excluded", risk=.25)
    assert neutral["neighbors"] == ["A", "B"]
    assert neutral["ranking"][0]["predicted_ari"] == .5
    assert cautious["ranking"][0]["algo"] == CANDIDATES[1]
    with pytest.raises(ValueError):
        predict(np.zeros(1), rows[:3], exclude="excluded")


def test_openml_substitution_is_reported_and_strictly_refused(monkeypatch):
    from clustbench import datasets_real
    from sklearn import datasets
    def unavailable(**kwargs):
        raise OSError("offline")
    monkeypatch.setattr(datasets_real, "_OPENML_CACHE", {})
    monkeypatch.setattr(datasets, "fetch_openml", unavailable)
    spec = benchmark.DataSpec(n_samples=100, n_features=4, centers=2, compactness=1., seed=1)
    with pytest.warns(UserWarning, match="falling back to synthetic"):
        assert benchmark.generate_with_provenance("glass", spec)[2] == "synthetic_fallback"
    with pytest.raises(benchmark.ProvenanceError):
        benchmark.generate_with_provenance("glass", spec, strict=True)


def test_external_labels_are_fresh_and_checked(tmp_path, monkeypatch):
    from clustbench.runners import external_runner
    from types import SimpleNamespace
    def execute(command, input, **options):
        request = json.loads(input)
        if "labels" in request["params"]:
            np.save(request["labels_path"], request["params"]["labels"])
        return SimpleNamespace(stdout="")
    monkeypatch.setattr(external_runner.subprocess, "run", execute)
    def run_external(params):
        return external_runner.run_external("fixture", np.ones((3, 2)), 2, params, tmp_path)
    good = run_external({"labels": [1, 0, 0]})
    with pytest.raises(RuntimeError, match="did not write"):
        run_external({})
    with pytest.raises(ValueError, match="integer label"):
        run_external({"labels": [1, 0]})
    assert np.array_equal(np.load(good["labels_path"]), [1, 0, 0])
