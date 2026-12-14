"""Choose between v3 and v4 using nested family-disjoint predictions.

The challenger must exceed v3 by 0.0 ARI. A single-class fold always predicts its observed class.
"""
from __future__ import annotations

import json
from ..training_data import training_cache
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import base as base_algos
from .base import Algorithm, AlgoResult, Step, register
from ._stacking import cross_fit
from .learned_router_v4 import _fingerprint_v4


@training_cache
def _load_training_data_v5() -> Optional[Dict[str, Any]]:
    return cross_fit(4, margin=0.0)


@training_cache
def _load_classifier_v5() -> Optional[Any]:
    """Train the stacker's RandomForest classifier.

    Returns the fitted classifier, or ``None`` without usable training rows.
    """

    cache = _load_training_data_v5()
    if cache is None:
        return None

    F = cache["F"]
    y = cache["y"]
    from sklearn.ensemble import RandomForestClassifier

    clf = RandomForestClassifier(
        n_estimators=50,
        max_depth=4,
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(F, y)
    return clf


# ---------------------------------------------------------------------------
# Algorithm class
# ---------------------------------------------------------------------------

@register
class Learned_router_v5(Algorithm):
    """Stacker over v3 (kNN-ARI) and v4 (GBR-ARI) routers.

    At inference, computes the v4 20-feature fingerprint, predicts
    ``use_v4`` via a RandomForestClassifier trained on historical wins,
    and forwards ``fit_predict`` to the chosen inner router. Carries
    the stacker's confidence in ``extra``.
    """

    def __init__(
        self,
        fallback: str = "pwcc_diverse",
        **kwargs: Any,
    ) -> None:
        self.name = "learned_router_v5"
        self.fallback = fallback
        # Inner routers are instantiated lazily.
        self._inner_v3: Optional[Algorithm] = None
        self._inner_v4: Optional[Algorithm] = None

    def _get_inner(self, which: str) -> Algorithm:
        # Imported lazily so module init doesn't double-load v3/v4
        # training data.
        if which == "v3":
            if self._inner_v3 is None:
                from .learned_router_v3 import Learned_router_v3
                self._inner_v3 = Learned_router_v3()
            return self._inner_v3
        if which == "v4":
            if self._inner_v4 is None:
                from .learned_router_v4 import Learned_router_v4
                self._inner_v4 = Learned_router_v4()
            return self._inner_v4
        raise ValueError(f"unknown inner router: {which}")

    def _fallback_dispatch(
        self, X: np.ndarray, k: Optional[int]
    ) -> AlgoResult:
        """Used when no v5 training data is available."""
        cls = base_algos.ALGO_REGISTRY.get(self.fallback)
        if cls is None:
            # Last-ditch: try v3 even though we have no training data.
            return self._get_inner("v3").fit_predict(X, k=k)
        return cls().fit_predict(X, k=k)

    def fit_predict(
        self, X: np.ndarray, k: Optional[int] = None
    ) -> AlgoResult:
        cache = _load_training_data_v5()

        if cache is None:
            inner = self._fallback_dispatch(X, k)
            return AlgoResult(
                labels=inner.labels,
                extra={
                    **(inner.extra or {}),
                    "router": "learned_stacker_v5",
                    "chose_router": None,
                    "reason": "no_training_data",
                },
                trajectory=inner.trajectory or [],
            )

        # Compute the v4 fingerprint (20 features). v5 doesn't accept
        # dataset_id/outlier_extremity in its public API (it's a
        # registered algo and the registry calls fit_predict(X, k)
        # only), so the dataset-meta features default to 0 — same
        # convention v4 uses for unknown inputs.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fp = _fingerprint_v4(X, k)
        fp_vec = np.array(
            [fp[name] for name in cache["feature_names"]],
            dtype=np.float64,
        )
        fp_norm = (fp_vec - cache["mean"]) / cache["std"]

        clf = _load_classifier_v5()

        # Stacker decision -------------------------------------------------
        if clf is None:
            chose_router = "v3"
            proba_v4 = 0.0
            reason = "classifier_unavailable_default_v3"
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                proba = clf.predict_proba(fp_norm[None, :])[0]
            # classes_ ordering: 0 = use_v3, 1 = use_v4.
            classes = clf.classes_.tolist()
            if 1 in classes:
                proba_v4 = float(proba[classes.index(1)])
            else:
                proba_v4 = 0.0
            chose_router = "v4" if proba_v4 > 0.5 else "v3"
            reason = "stacker_prediction"

        # Trajectory: fingerprint + stacker_decision, then inner shifted +2.
        trajectory: List[Step] = [
            Step(
                step_idx=0,
                cost=0.0,
                delta_cost=None,
                accepted=True,
                action={"type": "compute_fingerprint"},
                state={
                    "fingerprint": {kk: float(vv) for kk, vv in fp.items()},
                    "n_features": int(len(fp)),
                },
            ),
            Step(
                step_idx=1,
                cost=0.0,
                delta_cost=None,
                accepted=True,
                action={
                    "type": "stacker_decision",
                    "chose_router": chose_router,
                    "reason": reason,
                },
                state={
                    "v5_classifier_confidence": float(proba_v4),
                    "chose_router": chose_router,
                    "n_meta_training_tasks": int(cache["n_unique"]),
                    "n_v4_better": int(cache["n_v4_better"]),
                },
            ),
        ]

        # Forward dispatch -------------------------------------------------
        inner = self._get_inner(chose_router).fit_predict(X, k=k)

        if inner.trajectory:
            for s in inner.trajectory:
                trajectory.append(
                    Step(
                        step_idx=len(trajectory),
                        cost=s.cost,
                        delta_cost=s.delta_cost,
                        accepted=s.accepted,
                        action=s.action,
                        state=s.state,
                    )
                )

        return AlgoResult(
            labels=inner.labels,
            extra={
                **(inner.extra or {}),
                "router": "learned_stacker_v5",
                "chose_router": chose_router,
                "v5_classifier_confidence": float(proba_v4),
                "reason": reason,
                "n_meta_training_tasks": int(cache["n_unique"]),
                "n_v4_better": int(cache["n_v4_better"]),
                "inner_extra": dict(inner.extra or {}),
            },
            trajectory=trajectory,
        )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from sklearn.metrics import adjusted_rand_score

    from ..datasets import DataSpec, gen_circles, gen_mdcgen, gen_moons

    cases = [
        (
            "mdcgen-convex",
            gen_mdcgen(DataSpec(n_samples=400, n_features=8, centers=3,
                                compactness=1.0, seed=99)),
        ),
        (
            "mdcgen-outliers",
            gen_mdcgen(DataSpec(n_samples=400, n_features=8, centers=3,
                                compactness=1.0, seed=99, outliers=80)),
        ),
        (
            "moons",
            gen_moons(DataSpec(n_samples=400, n_features=4, centers=2,
                               compactness=1.0, seed=99)),
        ),
        (
            "circles",
            gen_circles(DataSpec(n_samples=400, n_features=4, centers=2,
                                 compactness=1.0, seed=99)),
        ),
    ]

    cache = _load_training_data_v5()
    if cache is not None:
        print(
            f"meta training set: n_unique={cache['n_unique']}  "
            f"n_v4_better={cache['n_v4_better']}/{cache['n_unique']}  "
            f"n_equal_ari={cache['n_equal_ari']}  "
            f"n_total={cache['n_total']}  "
            f"n_excluded={cache['n_excluded']}"
        )
    else:
        print("meta training set: unavailable")

    router = Learned_router_v5()
    for name, (X, y) in cases:
        k_target = int(len(np.unique(y[y >= 0])))
        res = router.fit_predict(X, k=k_target)
        mask = y >= 0
        if mask.sum() == 0:
            ari = float("nan")
        else:
            ari = adjusted_rand_score(y[mask], res.labels[mask])
        chose_router = res.extra.get("chose_router")
        conf = res.extra.get("v5_classifier_confidence", float("nan"))
        # The inner router's own "chose" is the algorithm it dispatched
        # to (e.g., "pwcc_diverse"). v3 puts it under "chose"; v4 too.
        inner_extra = res.extra.get("inner_extra", {})
        inner_chose = inner_extra.get("chose")
        print(
            f"{name:18s}  v5_chose_router={chose_router}  "
            f"proba_v4={conf:.3f}  "
            f"inner_chose={inner_chose}  "
            f"ari={ari:.3f}"
        )
