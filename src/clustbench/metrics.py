from __future__ import annotations
import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score, normalized_mutual_info_score


def compactness(X: np.ndarray, labels: np.ndarray) -> float:
    comps = []
    for lbl in set(labels):
        if lbl == -1:
            continue
        members = X[labels == lbl]
        if len(members) <= 1:
            continue
        c = members.mean(axis=0)
        comps.append(((members - c) ** 2).sum(axis=1).mean())
    return float(np.mean(comps)) if comps else float("nan")


def separation(X: np.ndarray, labels: np.ndarray) -> float:
    cents = []
    for lbl in set(labels):
        if lbl == -1:
            continue
        members = X[labels == lbl]
        if len(members) == 0:
            continue
        cents.append(members.mean(axis=0))
    if len(cents) < 2:
        return float("nan")
    cents = np.vstack(cents)
    # Mean squared pair distance via centroid scatter, without a k × k × d array.
    n = len(cents)
    return float(2 * np.sum((cents - cents.mean(axis=0)) ** 2) / (n - 1))


DUNN_LIMIT = 2000


def dunn_index(X: np.ndarray, labels: np.ndarray, *, seed=42) -> float:
    valid = [l for l in set(labels) if l != -1]
    if len(valid) < 2:
        return float("nan")
    # Draw once per cluster, in first-observation order so renaming
    # labels cannot change the sample. Reuse it for both distances.
    rng = np.random.default_rng(seed)
    clusters = []
    for label in dict.fromkeys(labels):
        if label == -1:
            continue
        members = X[labels == label]
        if len(members) > DUNN_LIMIT:
            members = members[rng.choice(len(members), DUNN_LIMIT, replace=False)]
        clusters.append(members)
    diam = max((pdist(c).max() for c in clusters if len(c) > 1), default=0)
    if not diam:
        return float("nan")
    mind = min(cdist(a, b).min() for i, a in enumerate(clusters) for b in clusters[i + 1:])
    return float(mind / diam)


def bundle_scores(X, labels, y_true=None, *, seed=42):
    labels = np.asarray(labels)
    if labels.shape != (len(X),):
        raise ValueError("Expected one label per observation")
    valid, counts = np.unique(labels[labels != -1], return_counts=True)
    singleton_only = len(valid) == len(X) and len(X) > 1
    if singleton_only:
        # All pairwise clusters are singletons. Avoid a quadratic scan.
        separation_score = float(2 * np.sum((X - X.mean(axis=0)) ** 2) / (len(X) - 1))
    out = {
        "compactness": None if singleton_only else compactness(X, labels),
        "separation": separation_score if singleton_only else separation(X, labels),
        "davies_bouldin": None,
        "silhouette": None,
        "dunn": None if singleton_only else dunn_index(X, labels, seed=seed),
        "dunn_approximate": bool(np.any(counts > DUNN_LIMIT)),
    }
    if 1 < len(set(labels)) < len(X):
        out["davies_bouldin"] = davies_bouldin_score(X, labels)
        # A subsample can contain only one class even if X has several.
        idx = slice(None)
        if len(X) > 5000:
            idx = np.random.default_rng(seed).choice(len(X), 5000, replace=False)
        if 1 < len(set(labels[idx])) < len(labels[idx]):
            out["silhouette"] = silhouette_score(X[idx], labels[idx])
    if y_true is not None:
        out["ari"] = adjusted_rand_score(y_true, labels)
        out["nmi"] = normalized_mutual_info_score(y_true, labels)
        out.update(inlier_scores(labels, y_true))
    return {k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in out.items()}


def inlier_scores(labels, y_true):
    """ARI / NMI restricted to ground-truth inliers (``y_true != -1``).

    Generators label injected outliers and noise points ``-1``. The plain ARI
    and NMI treat those points as one extra ground-truth class, which rewards
    an algorithm for lumping all outliers together and penalises it for
    assigning them to their nearest cluster. Scoring only the inliers removes
    that convention from the comparison. Returns ``None`` values when there
    are no injected outliers (the scores would equal ARI / NMI) or fewer than
    two inliers.
    """
    y_true = np.asarray(y_true)
    labels = np.asarray(labels)
    mask = y_true != -1
    if mask.all() or mask.sum() < 2:
        return {"ari_inliers": None, "nmi_inliers": None}
    return {
        "ari_inliers": float(adjusted_rand_score(y_true[mask], labels[mask])),
        "nmi_inliers": float(normalized_mutual_info_score(y_true[mask], labels[mask])),
    }
