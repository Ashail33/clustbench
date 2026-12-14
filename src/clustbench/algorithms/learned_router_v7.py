"""Choose between v3 and v6 using nested family-disjoint predictions.

The challenger must exceed v3 by 0.02 ARI. A single-class fold always predicts its observed class.
"""
from __future__ import annotations

import json
from ..training_data import training_cache
import warnings
from typing import Any, Dict, List, Optional

import numpy as np

from . import base as base_algos
from .base import Algorithm, AlgoResult, Step, register
from ._stacking import cross_fit
from .learned_router_v4 import _fingerprint_v4


@training_cache
def _load_training_data_v7() -> Optional[Dict[str, Any]]:
    return cross_fit(6, margin=0.02)


@training_cache
def _load_classifier_v7() -> Optional[Any]:
    """Train the stacker's RandomForest classifier.

    Returns the fitted classifier, or ``None`` without usable training rows.
    """

    cache = _load_training_data_v7()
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
class Learned_router_v7(Algorithm):
    """Stacker over v3 (fingerprint-kNN) and v6 (subsample-probe) routers.

    At inference, computes the 20-feature v4 fingerprint, predicts
    ``use_v6`` via a RandomForestClassifier trained on historical wins,
    and forwards ``fit_predict`` to the chosen inner router. Carries
    the stacker's confidence in ``extra``.
    """

    def __init__(
        self,
        fallback: str = "pwcc_diverse",
        **kwargs: Any,
    ) -> None:
        self.name = "learned_router_v7"
        self.fallback = fallback
        # Inner routers are instantiated lazily.
        self._inner_v3: Optional[Algorithm] = None
        self._inner_v6: Optional[Algorithm] = None

    def _get_inner(self, which: str) -> Algorithm:
        if which == "v3":
            if self._inner_v3 is None:
                from .learned_router_v3 import Learned_router_v3
                self._inner_v3 = Learned_router_v3()
            return self._inner_v3
        if which == "v6":
            if self._inner_v6 is None:
                from .learned_router_v6 import Learned_router_v6
                self._inner_v6 = Learned_router_v6()
            return self._inner_v6
        raise ValueError(f"unknown inner router: {which}")

    def _fallback_dispatch(
        self, X: np.ndarray, k: Optional[int]
    ) -> AlgoResult:
        """Used when no v7 training data is available."""
        cls = base_algos.ALGO_REGISTRY.get(self.fallback)
        if cls is None:
            return self._get_inner("v3").fit_predict(X, k=k)
        return cls().fit_predict(X, k=k)

    def fit_predict(
        self, X: np.ndarray, k: Optional[int] = None
    ) -> AlgoResult:
        cache = _load_training_data_v7()

        if cache is None:
            inner = self._fallback_dispatch(X, k)
            return AlgoResult(
                labels=inner.labels,
                extra={
                    **(inner.extra or {}),
                    "router": "learned_stacker_v7",
                    "chose_router": None,
                    "reason": "no_training_data",
                },
                trajectory=inner.trajectory or [],
            )

        # Defensive guard: if v6 isn't in the registry for some reason,
        # always dispatch to v3.
        v6_available = "learned_router_v6" in base_algos.ALGO_REGISTRY

        # Compute the v4 fingerprint (20 features). At inference time
        # the dataset-meta features default to 0 since the registry
        # only passes (X, k) — same convention v4/v5 use.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fp = _fingerprint_v4(X, k)
        fp_vec = np.array(
            [fp[name] for name in cache["feature_names"]],
            dtype=np.float64,
        )
        fp_norm = (fp_vec - cache["mean"]) / cache["std"]

        clf = _load_classifier_v7()

        # Stacker decision -------------------------------------------------
        if clf is None:
            chose_router = "v3"
            use_v6_proba = 0.0
            reason = "classifier_unavailable_default_v3"
        elif not v6_available:
            chose_router = "v3"
            use_v6_proba = 0.0
            reason = "v6_not_in_registry_default_v3"
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                proba = clf.predict_proba(fp_norm[None, :])[0]
            # classes_ ordering: 0 = use_v3, 1 = use_v6.
            classes = clf.classes_.tolist()
            if 1 in classes:
                use_v6_proba = float(proba[classes.index(1)])
            else:
                use_v6_proba = 0.0
            chose_router = "v6" if use_v6_proba > 0.5 else "v3"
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
                    "use_v6_proba": float(use_v6_proba),
                    "chose_router": chose_router,
                    "n_meta_training_tasks": int(cache["n_unique"]),
                    "n_v6_better": int(cache["n_v6_better"]),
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
                "router": "learned_stacker_v7",
                "chose_router": chose_router,
                "use_v6_proba": float(use_v6_proba),
                "reason": reason,
                "n_meta_training_tasks": int(cache["n_unique"]),
                "n_v6_better": int(cache["n_v6_better"]),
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

    cache = _load_training_data_v7()
    if cache is not None:
        print(
            f"meta training set: n_unique={cache['n_unique']}  "
            f"n_v6_better={cache['n_v6_better']}/{cache['n_unique']}  "
            f"n_total={cache['n_total']}  "
            f"n_excluded={cache['n_excluded']}"
        )
    else:
        print("meta training set: unavailable")

    router = Learned_router_v7()
    for name, (X, y) in cases:
        k_target = int(len(np.unique(y[y >= 0])))
        res = router.fit_predict(X, k=k_target)
        mask = y >= 0
        if mask.sum() == 0:
            ari = float("nan")
        else:
            ari = adjusted_rand_score(y[mask], res.labels[mask])
        chose_router = res.extra.get("chose_router")
        proba = res.extra.get("use_v6_proba", float("nan"))
        inner_extra = res.extra.get("inner_extra", {})
        inner_chose = inner_extra.get("chose")
        print(
            f"{name:18s}  v7_chose_router={chose_router}  "
            f"use_v6_proba={proba:.3f}  "
            f"inner_chose={inner_chose}  "
            f"ari={ari:.3f}"
        )
