"""Generate stacker targets without reusing scores trained on the outer test family."""
from collections import defaultdict
from contextlib import ExitStack
import warnings

import numpy as np
from sklearn.metrics import adjusted_rand_score

from ..stats import TASK_KEYS
from ..training_data import hold_out, load_training_rows
from .base import ALGO_REGISTRY
from .learned_router import _regenerate_task
from .learned_router_v4 import _fingerprint_v4


def cross_fit(challenger, margin):
    """Fit base routers on up to three deterministic, family-disjoint inner folds."""
    tasks = {}
    for row in load_training_rows():
        if row.get("algo", "").startswith("learned_router") or row.get("ari") is None:
            continue
        tasks[tuple(row.get(k) for k in TASK_KEYS)] = row
    families = sorted({row["dataset_id"] for row in tasks.values()})
    if len(families) < 2:
        return None
    folds = min(3, len(families))
    groups = defaultdict(list)
    excluded = equal = 0
    for i in range(folds):
        validation = families[i::folds]
        with ExitStack() as stack:
            for family in validation:
                stack.enter_context(hold_out(family))
            for row in tasks.values():
                if row["dataset_id"] not in validation:
                    continue
                pair = _regenerate_task(row)
                if pair is None:
                    excluded += 1
                    continue
                X, y = pair
                k = row["k_target"]
                try:
                    # Only use features available at prediction time.
                    fp = _fingerprint_v4(X, k)
                    names = sorted(fp)
                    vector = np.array([fp[name] for name in names], dtype=float)
                    scores = []
                    for version in (3, challenger):
                        router = ALGO_REGISTRY[f"learned_router_v{version}"]()
                        result = router.fit_predict(X.copy(), k=k)
                        scores.append(adjusted_rand_score(y, result.labels))
                except (ValueError, ArithmeticError, RuntimeError) as exc:
                    warnings.warn(f"Excluded {row['dataset_id']} from stacker training: {exc}")
                    excluded += 1
                    continue
                equal += int(scores[0] == scores[1])
                groups[tuple(vector.round(8))].append(scores)
    if not groups:
        return None
    features = np.array(list(groups))
    medians = np.array([np.median(scores, axis=0) for scores in groups.values()])
    labels = (medians[:, 1] > medians[:, 0] + margin).astype(int)
    mean, std = features.mean(axis=0), features.std(axis=0)
    std[std == 0] = 1.
    return {
        "F": (features - mean) / std, "y": labels, "feature_names": names,
        "mean": mean, "std": std, "n_total": len(tasks) - excluded,
        "n_unique": len(features), "n_excluded": excluded, "n_folds": folds,
        f"n_v{challenger}_better": int(labels.sum()), "n_equal_ari": equal,
    }
