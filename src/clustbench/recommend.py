"""Experimental, family-balanced recommendations from unlabeled geometry.

The ranking describes recorded benchmark configurations. Its spread is
empirical across neighbors, not a calibrated prediction interval.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform

from .algorithms.learned_router import _regenerate_task
from .stats import TASK_KEYS
from .training_data import load_training_rows

CANDIDATES = ("agglomerative", "dbscan", "gmm", "kmeans", "lmm", "spectral")


def geometry(X, k):
    """Bound the distance matrix to 512 rows. No clustering fit is required."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not X.shape[1] or not 2 <= k < len(X) or not np.isfinite(X).all():
        raise ValueError("Expected finite 2D data with 2 <= k < n_samples")
    n, d = X.shape
    if n > 512:
        X = X[np.random.default_rng(42).choice(n, 512, replace=False)]
    distances = pdist(X)
    scale = distances.mean()
    if scale == 0:
        raise ValueError("All sampled observations coincide")
    nearest = np.partition(squareform(distances), 1, axis=1)[:, 1]
    return np.array([np.log(n), np.log(d), np.log(k), distances.std() / scale,
                     nearest.mean() / scale, nearest.std() / scale,
                     np.quantile(distances, .95) / scale])


def reference():
    grouped = {}
    for row in load_training_rows():
        if row.get("algo") not in CANDIDATES or row.get("ari") is None:
            continue
        key = tuple(row.get(field) for field in TASK_KEYS)
        scores = grouped.setdefault(key, {})
        scores.setdefault(row["algo"], []).append(float(row["ari"]))
    observations = []
    for key, scores in grouped.items():
        if len(scores) != len(CANDIDATES):
            continue
        meta = dict(zip(TASK_KEYS, key))
        pair = _regenerate_task(meta)
        if pair is None:
            continue
        features = geometry(pair[0], meta["k_target"])
        target = np.array([np.mean(scores[a]) for a in CANDIDATES])
        if np.isfinite(target).all():
            observations.append((key, features, target))
    return observations


def predict(features, observations, *, exclude=None, neighbors=5, risk=0.25):
    """Use one nearest task per family. Penalize inconsistent historical ARI."""
    if neighbors < 2 or risk < 0 or not np.isfinite(risk):
        raise ValueError("Specify at least two neighbors and a finite nonnegative risk penalty")
    rows = [r for r in observations if r[0][0] != exclude]
    if len({r[0][0] for r in rows}) < 2:
        raise ValueError("Need at least two independent training families")
    X = np.stack([r[1] for r in rows])
    scale = X.std(axis=0)
    scale[scale < 1e-10] = 1.
    distances = np.linalg.norm((X - features) / scale, axis=1)
    selected = {}
    for i in np.argsort(distances, kind="stable"):
        selected.setdefault(rows[i][0][0], i)
        if len(selected) == neighbors:
            break
    scores = np.stack([rows[i][2] for i in selected.values()])
    avg, sd = scores.mean(axis=0), scores.std(axis=0, ddof=1)
    utilities = avg - risk * sd
    ranking = [{"algo": CANDIDATES[i], "predicted_ari": float(avg[i]),
                "family_sd": float(sd[i]), "utility": float(utilities[i])}
               for i in np.argsort(-utilities, kind="stable")]
    return {"neighbors": list(selected), "risk": risk, "ranking": ranking}


def recommend(X, k, *, exclude=None, **options):
    return predict(geometry(X, k), reference(), exclude=exclude, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path, help="numeric .npy feature matrix")
    parser.add_argument("--k", required=True, type=int)
    parser.add_argument("--exclude", help="benchmark dataset ID to hold out")
    parser.add_argument("--risk", type=float, default=.25)
    args = parser.parse_args()
    print(json.dumps(recommend(np.load(args.features, allow_pickle=False), args.k,
                               exclude=args.exclude, risk=args.risk), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
