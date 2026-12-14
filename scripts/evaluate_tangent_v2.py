"""Reproduce the v2 comparison. Use --download to cache checksummed UCI archives."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from clustbench.algorithms.base import ALGO_REGISTRY
from evaluate_adaptive_graph import confirmation, configured, validation

# Dataset ID, slug, member, rows, features, groups, SHA-256 of UCI archive.
ARCHIVES = [
    (236, "seeds", "seeds_dataset.txt", 210, 7, 3,
     "5033bd71b24592fa70d9b3cc5be02332dc6d03d0b27e6655e6d553f39afab323"),
    (267, "banknote+authentication", "data_banknote_authentication.txt", 1372, 4, 2,
     "1e2acd9a2085fadf3d8145c12d3d22af853320d52294a6590c2eaf75fdc05227"),
    (212, "vertebral+column", "column_3C.dat", 310, 6, 3,
     "899ed1d137ceb4c36d59fa35f3cbab39ec3b78fd3ca1fdaf2fae155459c1372f"),
    (52, "ionosphere", "ionosphere.data", 351, 34, 2,
     "4d218ece62756c99659011a13052d06464f13cb2b3d0410ce2aef16de1403860"),
    (151, "connectionist+bench+sonar+mines+vs+rocks", "sonar.all-data", 208, 60, 2,
     "088b0b6813fb5ab84736bc2a1e3d6bb886e317520d2f2c04152e2ed65af7a18d"),
]
PAIR = ["tangent_graph", "tangent_graph_v2"]
METHODS = PAIR + ["spectral", "gmm", "kmeans", "lmm"]


def real(cache, download):
    for uid, slug, member, n, d, k, digest in ARCHIVES:
        path = cache / f"{uid}.zip"
        if download and not path.exists():
            cache.mkdir(parents=True, exist_ok=True)
            with urlopen(f"https://archive.ics.uci.edu/static/public/{uid}/{slug}.zip",
                         timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"UCI {uid} archive changed")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid archive {uid}")
        with ZipFile(path) as archive, archive.open(member) as stream:
            df = pd.read_csv(stream, header=None, sep=r"\s+" if uid in (236, 212) else ",")
        if df.shape != (n, d+1) or df.isna().any().any() or df.iloc[:, -1].nunique() != k:
            raise ValueError(f"Unexpected UCI {uid} schema")
        X = StandardScaler().fit_transform(df.iloc[:, :-1])
        y = df.iloc[:, -1].to_numpy()
        # One shared shuffle avoids relying on class-sorted archive order.
        order = np.random.default_rng(20261214).permutation(n)
        for view, Z in [("standard", X), ("pca2", PCA(2, svd_solver="full").fit_transform(X))]:
            yield str(uid), view, 20261214, Z[order], y[order], k


def challenge():
    """Unseen parameter combinations, with rotations, both handednesses and unequal priors."""
    for seed in range(9401, 9411):
        rng = np.random.default_rng(seed)
        y = np.repeat([0, 1], [360, 240])
        t = rng.uniform(size=len(y))
        angle = rng.uniform(2.6, 4.6) * np.pi * t * (-1)**seed + y*np.pi + rng.uniform(0, 6)
        arms = (.3+t[:, None]) * np.column_stack((np.cos(angle), np.sin(angle)))
        blobs = rng.normal(size=arms.shape)
        for family, X in [
            ("spirals", arms + rng.normal(0, .045, arms.shape)),
            ("overlap", blobs + np.column_stack((y * rng.uniform(2.5, 3.8), y * .5))),
            ("unequal", blobs * (.5 + .8*y[:, None]) + 2.4*y[:, None]),
        ]:
            transform, _ = np.linalg.qr(rng.normal(size=(2, 2)))
            order = rng.permutation(len(y))
            Z = X @ transform + rng.normal(size=2)
            yield family, family, seed, Z[order], y[order], 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/uci"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    suites = [
        ("uci", real(args.cache, args.download), 10),
        ("challenge", challenge(), 30),
        ("targets", confirmation(), 30),
        ("stress", validation(), 40),
        ("demo", configured("paper.demo"), 140),
        ("ood", configured("unseen"), 35),
    ]
    rows = []
    with threadpool_limits(1):
        for suite, tasks, expected in suites:
            methods = METHODS if suite in ("uci", "challenge") else PAIR
            start = len(rows)
            for family, config, seed, X, y, k in tasks:
                for method in methods:
                    result = ALGO_REGISTRY[method]().fit_predict(X.copy(), k=k)
                    rows.append(dict(suite=suite, family=family, config=config, seed=seed,
                                     n=len(X), d=X.shape[1], k=k, algorithm=method,
                                     route=result.extra.get("method", method),
                                     rejected=int(np.sum(result.labels == -1)),
                                     ari=adjusted_rand_score(y, result.labels)))
            if len(rows) - start != expected * len(methods):
                raise ValueError(f"Unexpected task count for {suite}")
    df = pd.DataFrame(rows)
    if df.duplicated(["suite", "family", "config", "seed", "algorithm"]).any():
        raise ValueError("Duplicate score")
    df.to_csv(args.out, index=False, float_format="%.9f")
    print(df.groupby(["suite", "algorithm"]).ari.mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
