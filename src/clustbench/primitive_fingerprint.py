"""Behavioral features for individual typed mathematical primitives.

Reference probes are deliberately small, fixed, and label-free. The
canonical graph is still the executable identity. These features are
sampled evidence, not proofs of semantic equivalence.
"""
from __future__ import annotations

import numpy as np

from .math_graph import PRIMITIVES, Graph

FINGERPRINT_VERSION = "primitive-probes-v1"
STAT_NAMES = ("mean", "std", "min", "max", "rms", "zero_fraction")


def _fixtures(x, c):
    diff = x[:, None, :] - c[None, :, :]
    score = (diff ** 2).sum(axis=2)
    exp = np.exp(-(score - score.min(axis=1, keepdims=True)))
    return {"points": x, "centers": c, "difference": diff, "score": score,
            "labels": score.argmin(axis=1), "weights": exp / exp.sum(axis=1, keepdims=True)}


def _probes():
    x = np.array([[-2., 1.], [-1., -1.], [0., 0.], [1., 2.], [3., -2.]])
    c = np.array([[-1., 0.], [2., 1.]])
    rot = np.array([[0., -1.], [1., 0.]])
    return (
        _fixtures(x, c),
        _fixtures(x * 3, c * 3),
        _fixtures(x + 5, c + 5),
        _fixtures(x @ rot, c @ rot),
        _fixtures(x * np.array([1., .1]), c * np.array([1., .1])),
        _fixtures(np.vstack((x, [[20., -15.]])), c),
    )


def primitive_fingerprint(name: str, parameter: float | None = None) -> np.ndarray:
    p = PRIMITIVES[name]
    if p.parameter is not None and (parameter is None or
            not np.isfinite(parameter) or parameter <= 0):
        raise ValueError("Positive finite temperature required")
    if p.parameter is None and parameter is not None:
        raise ValueError("Unexpected parameter")
    features = []
    baseline = None
    for fixture in _probes():
        args = [fixture[t] for t in p.inputs]
        if parameter is not None:
            args.append(parameter)
        result = np.asarray(p.fn(*args), dtype=np.float64)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite primitive output")
        a = result.ravel()
        stats = [a.mean(), a.std(), a.min(), a.max(), np.sqrt(np.mean(a ** 2)),
                 np.mean(a == 0)]
        if baseline is None:
            baseline = result
        comparable = result.shape == baseline.shape
        # Raw coordinate effects: not assumed to be rotation invariant.
        delta = np.sqrt(np.mean((result - baseline) ** 2)) if comparable else 0.
        features.extend([*stats, float(comparable), delta])
    return np.asarray(features, dtype=np.float64)


def encode_with_behaviour(graph: Graph, output: str):
    """Attach the same 48-D probe signature to every primitive occurrence.

    Input nodes receive zero features and a false presence flag, not a
    fabricated function signature. Parameterized occurrences are probed
    with their actual bound parameters.
    """
    base = graph.encoding(output)
    rows = []
    for node in graph.nodes:
        if node.op in PRIMITIVES:
            rows.append(np.r_[1., primitive_fingerprint(node.op, node.parameter)])
        else:
            rows.append(np.zeros(49))
    return {**base, "fingerprint_version": FINGERPRINT_VERSION,
            "features": np.column_stack((base["features"], np.stack(rows)))}
