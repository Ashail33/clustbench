"""Reproduce the adaptive graph pilot. See docs/reports/adaptive_graph.md."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from clustbench.algorithms.base import ALGO_REGISTRY
from clustbench.benchmark import DataSpec, generate_with_provenance
from clustbench.training_data import hold_out, training_path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["lmm", "lmm_mcg_dual", "learned_router_v4", "trimmed_lmm", "adaptive_graph"]


def development():
    cfg = yaml.safe_load((ROOT / "configs/benchmark.paper.demo.yaml").read_text())
    for i, ds in enumerate(cfg["datasets"]):
        keys = ["n_samples", "n_features", "k_targets", "compactness", "outliers",
                "noise", "density", "outlier_extremity"]
        axes = [ds.get(key, [default]) for key, default in zip(keys, [None]*4 + [0, 0, 1, 1])]
        for j, (n, d, k, c, o, z, g, e) in enumerate(product(*axes)):
            for seed in cfg["seeds"]:
                spec = DataSpec(n, d, k, c, seed, o, z, g, e)
                X, y, _ = generate_with_provenance(ds["id"], spec, strict=True)
                yield ds["id"], f"{i}.{j}", seed, X, y, k


def stress(seed):
    """Eight fixed challenges, generated independently of the registered datasets."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(3), 150)
    t = rng.uniform(0, 2 * np.pi, len(y))
    unit = np.column_stack((np.cos(t), np.sin(t)))
    yield "elliptic_shells", unit * (1 + y[:, None]) * [2, 1] + rng.normal(0, .05, unit.shape), y
    x = rng.uniform(-3, 3, len(y))
    yield "sine_tracks", np.column_stack((x, np.sin(2*x) + y + rng.normal(0, .06, len(y)))), y
    a = rng.normal(size=(len(y), 6))
    a[:, 0] += 3.5 * y
    yield "elongated", a * [12, 4, 1, 1, 1, 1], y
    yield "rotated_subspace", a @ rng.normal(size=(6, 48)) + rng.normal(size=(len(y), 48)), y
    centers = np.eye(3, 8) * 5
    yield "student_clouds", centers[y] + rng.standard_t(4, (len(y), 8)), y
    yield "sparse_minority", centers[y] + rng.normal(size=(len(y), 8)) * (1 + 2*(y == 2)[:, None]), y
    clean = centers[y] + rng.normal(size=(len(y), 8))
    yield "box_noise", np.vstack((clean, rng.uniform(-14, 14, (90, 8)))), np.r_[y, -np.ones(90, int)]
    yield "uniform_bridge", np.vstack((clean, rng.uniform(-2, 5, (90, 8)))), np.r_[y, -np.ones(90, int)]


def validation():
    for seed in range(6101, 6106):
        for family, X, y in stress(seed):
            order = np.random.default_rng(seed).permutation(len(X))
            yield family, family, seed, X[order], y[order], 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["development", "validation"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not training_path().is_file():
        raise FileNotFoundError(training_path())
    tasks = development if args.split == "development" else validation
    rows = []
    with threadpool_limits(1):
        for family, config, seed, X, y, k in tasks():
            mask = y != -1
            with hold_out(family):
                for name in METHODS:
                    result = ALGO_REGISTRY[name]().fit_predict(X.copy(), k=k)
                    labels = result.labels
                    rows.append(dict(family=family, config=config, seed=seed, algorithm=name,
                                     ari=adjusted_rand_score(y, labels),
                                     inliers=adjusted_rand_score(y[mask], labels[mask]),
                                     rejected=int(np.sum(labels == -1))))
    scores = pd.DataFrame(rows)
    scores.to_csv(args.output, index=False, float_format="%.9f")
    print(scores.groupby(["family", "algorithm"]).ari.mean().unstack().round(4).to_string())
    print(scores.groupby("algorithm").ari.mean())


if __name__ == "__main__":
    main()
