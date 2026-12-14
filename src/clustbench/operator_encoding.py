"""Experimental operator encoding, independent of fixed policy action IDs.

A descriptor encodes a typed state-transition contract and a sampled behavioural
signature. It is not a proof of semantic equivalence, and is intentionally kept
separate from the production RL policy/checkpoint format.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .rl_env import Action, ClusteringState, PRIMITIVE_FUNCS

FIELDS = ("embedding", "labels", "centers", "k_target")
PARAM_KINDS = ("count", "fraction", "distance", "point_index", "center_index", "seed")
EFFECT_NAMES = (
    "partition_change", "noise_change", "noise_membership_change",
    "cluster_count_change", "embedding_dim_change", "geometry_change",
    "log_geometry_scale", "centers_present_after", "center_count_change",
    "center_motion", "center_motion_defined",
)
ENCODING_VERSION = "operator-v1"


@dataclass(frozen=True)
class Parameter:
    name: str
    kind: str


@dataclass(frozen=True)
class Operator:
    """Manually declared contract; the callable must return a fresh state."""
    name: str
    fn: Callable[[ClusteringState, dict[str, Any]], ClusteringState]
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    parameters: tuple[Parameter, ...] = ()
    requires_centers: bool = False
    requires_partition: bool = False

    def structural_vector(self) -> np.ndarray:
        if not set(self.reads + self.writes).issubset(FIELDS):
            raise ValueError("Unknown field in operator contract")
        if any(p.kind not in PARAM_KINDS for p in self.parameters):
            raise ValueError("Unknown parameter kind")
        return np.array(
            [float(f in self.reads) for f in FIELDS]
            + [float(f in self.writes) for f in FIELDS]
            + [sum(p.kind == kind for p in self.parameters) for kind in PARAM_KINDS]
            + [self.requires_centers, self.requires_partition], dtype=np.float64
        )

    def applicable(self, state: ClusteringState) -> bool:
        return bool(
            (not self.requires_centers or
             (state.centers is not None and len(state.centers) > 0))
            and (not self.requires_partition or np.any(state.labels >= 0))
        )


def _operator(action, reads, writes, parameters=(), **requirements):
    return Operator(action.value, PRIMITIVE_FUNCS[action], tuple(reads), tuple(writes),
                    tuple(Parameter(*p) for p in parameters), **requirements)


OPERATORS = {
    op.name: op for op in (
        _operator(Action.KPP_INIT, ("embedding", "k_target"), ("centers",),
                  (("k", "count"), ("seed", "seed"), ("n_restarts", "count"))),
        _operator(Action.ASSIGN_TO_CENTERS, ("embedding", "centers"), ("labels",),
                  requires_centers=True),
        _operator(Action.UPDATE_CENTERS, ("embedding", "labels", "centers", "k_target"),
                  ("centers",), requires_partition=True),
        _operator(Action.MEDOID_SWAP, ("embedding", "centers"), ("centers",),
                  (("out_idx", "center_index"), ("in_idx", "point_index")),
                  requires_centers=True),
        _operator(Action.WARD_MERGE, ("embedding", "labels"), ("labels", "centers"),
                  requires_partition=True),
        _operator(Action.DENSITY_PARTITION, ("embedding",), ("labels", "centers"),
                  (("eps", "distance"), ("min_samples", "count"))),
        _operator(Action.EIGEN_EMBED, ("embedding",), ("embedding", "centers"),
                  (("n_components", "count"), ("n_neighbors", "count"))),
        _operator(Action.OUTLIER_TRIM, ("embedding", "labels"), ("labels",),
                  (("q", "fraction"), ("n_neighbors", "count"))),
    )
}


def _copy_state(s):
    return s.replace(X=s.X.copy(), embedding=s.embedding.copy(), labels=s.labels.copy(),
                     centers=None if s.centers is None else s.centers.copy())


def _pairs(n, limit=4096):
    # Deterministic bounded pair sampling for large states; full pairs for probes.
    if n < 2:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n * (n - 1) // 2 <= limit:
        return np.triu_indices(n, 1)
    rng = np.random.default_rng(814)
    i = rng.integers(0, n, size=limit)
    j = (i + rng.integers(1, n, size=limit)) % n
    return i, j


def _distance_vector(x, i, j):
    return np.linalg.norm(np.asarray(x, dtype=np.float64)[i] - x[j], axis=1)


def transition_vector(before: ClusteringState, after: ClusteringState) -> np.ndarray:
    """Describe change, not quality; invariant to a permutation of label IDs.

    Geometry change compares relative pairwise distances rather than coordinates,
    so rotations/reflections and embedding dimension changes are supported.
    Center motion compares unordered center sets in a common coordinate space.
    Its mask distinguishes unavailable motion from zero motion.
    """
    n = len(before.labels)
    if len(after.labels) != n or len(after.embedding) != n:
        raise ValueError("Operator changed sample cardinality")
    a, b = before.labels, after.labels
    i, j = _pairs(n)
    co_a = (a[i] == a[j]) & (a[i] >= 0)
    co_b = (b[i] == b[j]) & (b[i] >= 0)
    mean = lambda x: float(np.mean(x)) if len(x) else 0.0
    count = lambda labels: len(np.unique(labels[labels >= 0]))
    da = _distance_vector(before.embedding, i, j)
    db = _distance_vector(after.embedding, i, j)
    sa, sb = mean(da), mean(db)
    eps = 1e-12
    geometry = mean(np.abs(da / max(sa, eps) - db / max(sb, eps)))
    ca, cb = before.centers, after.centers
    ka, kb = (0 if ca is None else len(ca)), (0 if cb is None else len(cb))
    # Center locations in different embedding spaces are not comparable.
    same_space = np.array_equal(before.embedding, after.embedding)
    defined = bool(ka and kb and same_space and ca.shape[1] == cb.shape[1])
    motion = 0.0
    if defined:
        dist = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)
        motion = (mean(dist.min(axis=0)) + mean(dist.min(axis=1))) / (2 * max(sa, eps))
    vector = np.array([
        mean(co_a != co_b),
        mean(b < 0) - mean(a < 0),
        mean((a < 0) != (b < 0)),
        (count(b) - count(a)) / max(1, before.k_target),
        (after.embedding.shape[1] - before.embedding.shape[1]) / max(1, before.embedding.shape[1]),
        geometry,
        np.log((sb + eps) / (sa + eps)),
        float(kb > 0),
        (kb - ka) / max(1, before.k_target),
        motion,
        float(defined),
    ], dtype=np.float64)
    if not np.isfinite(vector).all():
        raise ValueError("Non-finite operator effect")
    return vector


@dataclass(frozen=True)
class Probe:
    name: str
    state: ClusteringState


def default_probes(seed: int = 0) -> tuple[Probe, ...]:
    """Fixed unlabeled interventions on geometry and partition state.

    These are development probes, NOT independent benchmark test datasets.
    """
    rng = np.random.default_rng(seed)
    n = 48
    blobs = rng.normal(0, .35, (n, 2)) + np.repeat([[-2., 0.], [2., 0.]], n // 2, axis=0)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rings = np.column_stack((np.cos(t), np.sin(t))) * np.repeat([1., 2.], n // 2)[:, None]
    rings += rng.normal(0, .03, rings.shape)
    elongated = blobs @ np.array([[1., 0., 0.], [1., .15, .3]])
    contaminated = blobs.copy()
    contaminated[-3:] += np.array([0., 9.])
    out = []
    for name, x in (("blobs", blobs), ("rings", rings), ("elongated", elongated),
                    ("outliers", contaminated)):
        for phase in ("uninitialized", "assigned"):
            x = x.astype(np.float32)
            labels = rng.integers(0, 2, n, dtype=np.int64)
            centers = None
            if phase == "assigned":
                centers = x[[0, n // 2]].copy()
                labels = np.argmin(((x[:, None] - centers[None, :]) ** 2).sum(axis=2), axis=1)
            out.append(Probe(name + "/" + phase, ClusteringState(
                X=x.copy(), embedding=x.copy(), labels=labels, centers=centers,
                k_target=2, step_idx=0, cost=0., silhouette=0.,
            )))
    return tuple(out)


def probe_params(op: Operator, s: ClusteringState) -> dict[str, Any]:
    """A versioned reference intervention; not a search over hyperparameters."""
    candidates = {
        "k": s.k_target, "seed": 0, "n_restarts": 5,
        "out_idx": 0, "in_idx": len(s.labels) // 2,
        "eps": None, "min_samples": 5, "n_components": 2,
        "n_neighbors": 10, "q": .1,
    }
    return {p.name: candidates[p.name] for p in op.parameters if p.name in candidates}


def encode_operator(op: Operator, probes: Sequence[Probe] | None = None,
                    params: Mapping[str, Any] | None = None) -> np.ndarray:
    """Concatenate structural and per-probe effect vectors with explicit masks.

    Per-probe status is (applicable, executed_and_valid). A successful no-op
    and a failed/inapplicable probe are distinguishable, except where a legacy
    primitive catches its own errors and silently returns its input.
    """
    probes = default_probes() if probes is None else probes
    parts = [op.structural_vector()]
    for probe in probes:
        s = probe.state
        applicable = op.applicable(s)
        success = False
        effects = np.zeros(len(EFFECT_NAMES), dtype=np.float64)
        if applicable:
            try:
                args = probe_params(op, s)
                args.update(params or {})
                after = op.fn(_copy_state(s), args)
                effects = transition_vector(s, after)
                success = True
            except Exception:
                pass  # Failure is explicitly masked, never treated as success.
        parts.append(np.r_[float(applicable), float(success), effects])
    return np.concatenate(parts)


def candidate_features(state: ClusteringState, operator_encoding: np.ndarray) -> np.ndarray:
    """Input to a shared action-conditioned scorer Q(state, operator).

    The descriptor contains no action-name ID. The scorer itself is future work.
    """
    return np.concatenate((state.to_features().astype(np.float64), operator_encoding))
