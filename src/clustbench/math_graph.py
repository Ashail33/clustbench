"""Typed mathematical graph, exact serialization and bounded interpreter.

Experimental, not a learned embedding. The canonical graph retains exact
operation identity, ordered wiring and parameters; neural features are a
separate view. No eval, source-code generation or arbitrary callable execution.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Callable

import numpy as np


VERSION = "math-graph-v1"
TYPES = ("points", "centers", "difference", "score", "labels", "weights")
# Stable order is part of the versioned feature schema.
PROPERTIES = ("arithmetic", "reduction", "selection", "aggregation", "initialization",
              "normalization", "nonnegative_output", "uses_randomness")
MAX_NODES = 64
MAX_WORK = 10_000_000  # element-count guard for the largest dense intermediate


@dataclass(frozen=True)
class Primitive:
    inputs: tuple[str, ...]
    output: str
    properties: tuple[str, ...]
    fn: Callable
    parameter: str | None = None  # optional scalar parameter schema

    def features(self):
        # Ordered input slots, not a bag of input types.
        slots = [self.inputs[i] if i < len(self.inputs) else None for i in range(3)]
        return [
            *[int(t == x) for t in slots for x in TYPES],
            *[int(self.output == x) for x in TYPES],
            *[int(p in self.properties) for p in PROPERTIES],
            int(self.parameter == "positive_temperature"),
        ]


def _diff(x, c):
    return x[:, None, :] - c[None, :, :]


def _cosine(x, c):
    nx = np.linalg.norm(x, axis=1)
    nc = np.linalg.norm(c, axis=1)
    den = nx[:, None] * nc[None, :]
    sim = np.divide(x @ c.T, den, out=np.zeros_like(den), where=den > 0)
    return 1 - np.clip(sim, -1, 1)


def _softmin(s, temperature):
    logits = -(s - s.min(axis=1, keepdims=True)) / temperature
    ex = np.exp(logits)
    return ex / ex.sum(axis=1, keepdims=True)


def _aggregate(x, labels, old, reducer):
    result = old.copy()
    for i in range(len(old)):
        members = x[labels == i]
        if len(members):
            result[i] = reducer(members, axis=0)
    return result


def _weighted(x, weights, old):
    mass = weights.sum(axis=0)
    return np.divide(weights.T @ x, mass[:, None], out=old.copy(),
                     where=mass[:, None] > 0)


PRIMITIVES = {
    "pair_subtract": Primitive(("points", "centers"), "difference", ("arithmetic",), _diff),
    "square": Primitive(("difference",), "difference",
                        ("arithmetic", "nonnegative_output"), np.square),
    "absolute": Primitive(("difference",), "difference",
                          ("arithmetic", "nonnegative_output"), np.abs),
    "sum_features": Primitive(("difference",), "score", ("reduction",),
                              lambda a: a.sum(axis=2)),
    "max_features": Primitive(("difference",), "score", ("reduction",),
                              lambda a: a.max(axis=2)),
    "sqrt_nonnegative": Primitive(("score",), "score",
                                  ("arithmetic", "nonnegative_output"),
                                  lambda a: np.sqrt(np.maximum(a, 0))),
    "cosine_distance": Primitive(("points", "centers"), "score",
                                 ("arithmetic", "nonnegative_output"), _cosine),
    "argmin": Primitive(("score",), "labels", ("selection", "nonnegative_output"),
                        lambda a: a.argmin(axis=1)),
    "softmin": Primitive(("score",), "weights", ("normalization", "nonnegative_output"),
                         _softmin, "positive_temperature"),
    "argmax": Primitive(("weights",), "labels", ("selection", "nonnegative_output"),
                        lambda a: a.argmax(axis=1)),
    "group_mean": Primitive(("points", "labels", "centers"), "centers",
                            ("aggregation",), lambda x, l, c: _aggregate(x, l, c, np.mean)),
    "group_median": Primitive(("points", "labels", "centers"), "centers",
                              ("aggregation",), lambda x, l, c: _aggregate(x, l, c, np.median)),
    "weighted_mean": Primitive(("points", "weights", "centers"), "centers",
                               ("aggregation",), _weighted),
}


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple[int, ...] = ()
    parameter: float | None = None


@dataclass(frozen=True)
class Graph:
    """A topologically ordered, typed expression graph.

    Node IDs are positional. Input nodes x/c denote the dataset and current
    centers. Edge order preserves argument roles. The final node is the output.
    """
    nodes: tuple[Node, ...]

    def validate(self, output: str) -> tuple[str, ...]:
        if not 1 <= len(self.nodes) <= MAX_NODES:
            raise ValueError("Invalid graph size")
        types = []
        for i, node in enumerate(self.nodes):
            if node.op in ("x", "c"):
                if node.args or node.parameter is not None:
                    raise ValueError("Input nodes cannot have arguments")
                types.append("points" if node.op == "x" else "centers")
                continue
            if node.op not in PRIMITIVES:
                raise ValueError("Unknown primitive: " + node.op)
            p = PRIMITIVES[node.op]
            if any(type(j) is not int or not 0 <= j < i for j in node.args):
                raise ValueError("Edges must reference earlier nodes")
            if tuple(types[j] for j in node.args) != p.inputs:
                raise ValueError("Type mismatch for " + node.op)
            if p.parameter is None:
                if node.parameter is not None:
                    raise ValueError("Unexpected parameter")
            elif (type(node.parameter) not in (int, float)
                  or not math.isfinite(node.parameter) or node.parameter <= 0):
                raise ValueError("Temperature must be finite and positive")
            types.append(p.output)
        if types[-1] != output:
            raise ValueError("Wrong graph output type")
        return tuple(types)

    def evaluate(self, x, c, output):
        types = self.validate(output)
        n, d = x.shape
        k = len(c)
        expected = {"points": (n, d), "centers": (k, d), "difference": (n, k, d),
                    "score": (n, k), "labels": (n,), "weights": (n, k)}
        values = []
        for node, kind in zip(self.nodes, types):
            if math.prod(expected[kind]) > MAX_WORK:
                raise ValueError("Dense intermediate exceeds element budget")
            if node.op == "x":
                result = x
            elif node.op == "c":
                result = c
            else:
                p = PRIMITIVES[node.op]
                args = [values[j] for j in node.args]
                if node.parameter is not None:
                    args.append(node.parameter)
                result = p.fn(*args)
            if result.shape != expected[kind] or not np.isfinite(result).all():
                raise ValueError("Invalid result for " + node.op)
            if kind == "labels" and (not np.issubdtype(result.dtype, np.integer)
                                     or np.any(result < 0) or np.any(result >= k)):
                raise ValueError("Invalid cluster indices")
            values.append(result)
        return values[-1]

    def to_record(self):
        return [{"op": n.op, "args": list(n.args), "parameter": n.parameter}
                for n in self.nodes]

    @classmethod
    def from_record(cls, record):
        return cls(tuple(Node(n["op"], tuple(n["args"]), n["parameter"]) for n in record))

    def encoding(self, output):
        """Graph-learning view: node features, role-aware edges, exact parameters.

        The graph's serialized record, not these lossy semantic features,
        remains the executable identity. Categorical IDs are stable in v1.
        """
        types = self.validate(output)
        vocabulary = ("x", "c", *PRIMITIVES)
        features, edges = [], []
        for i, node in enumerate(self.nodes):
            p = PRIMITIVES.get(node.op)
            semantic = p.features() if p else Primitive((), types[i], (), lambda: None).features()
            features.append([*[int(node.op == v) for v in vocabulary], *semantic,
                             int(node.parameter is not None), node.parameter or 0.0])
            edges.extend((j, i, slot) for slot, j in enumerate(node.args))
        return {"features": np.asarray(features, dtype=np.float64),
                "edges": np.asarray(edges, dtype=np.int64).reshape(-1, 3),
                "output_node": len(self.nodes) - 1}


@dataclass(frozen=True)
class Program:
    """Bounded center-based clustering grammar (not yet a general DSL)."""
    update: Graph
    assign: Graph
    max_iter: int = 30
    tolerance: float = 1e-6
    initialization: str = "sample_points"

    def validate(self):
        self.update.validate("centers")
        self.assign.validate("labels")
        if type(self.max_iter) is not int or not 1 <= self.max_iter <= 100:
            raise ValueError("max_iter must be 1..100")
        if (type(self.tolerance) not in (int, float) or
                not math.isfinite(self.tolerance) or self.tolerance < 0):
            raise ValueError("Invalid tolerance")
        if self.initialization != "sample_points":
            raise ValueError("Unknown initializer")

    def serialize(self):
        self.validate()
        return json.dumps({"version": VERSION, "initialization": self.initialization,
                           "control": "repeat_until_center_shift",
                           "max_iter": self.max_iter, "tolerance": self.tolerance,
                           "update": self.update.to_record(),
                           "assign": self.assign.to_record()},
                          sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def deserialize(cls, text):
        obj = json.loads(text)
        if obj["version"] != VERSION or obj["control"] != "repeat_until_center_shift":
            raise ValueError("Unsupported program encoding")
        program = cls(Graph.from_record(obj["update"]), Graph.from_record(obj["assign"]),
                      obj["max_iter"], obj["tolerance"], obj["initialization"])
        program.validate()
        return program

    def encoding(self):
        self.validate()
        return {"version": VERSION, "initialization": [1.0],
                "control": [1.0, float(self.max_iter), float(self.tolerance)],
                "update": self.update.encoding("centers"),
                "assign": self.assign.encoding("labels")}

    def fit_predict(self, x, k, seed=0):
        self.validate()
        x = np.asarray(x, dtype=np.float64)
        if (x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all()
                or type(k) is not int or not 1 <= k <= len(x)):
            raise ValueError("Expected finite 2D data and valid k")
        rng = np.random.default_rng(seed)
        centers = x[rng.choice(len(x), size=k, replace=False)].copy()
        for _ in range(self.max_iter):
            nxt = self.update.evaluate(x, centers, "centers")
            delta = np.linalg.norm(nxt - centers, axis=1).max()
            centers = nxt
            if delta <= self.tolerance:
                break
        return self.assign.evaluate(x, centers, "labels")


def centroid_program(distance="squared_euclidean", update="group_mean", temperature=1.0):
    """Examples generated from interchangeable mathematical subgraphs."""
    nodes = [Node("x"), Node("c")]
    if distance == "cosine":
        nodes.append(Node("cosine_distance", (0, 1)))
    else:
        nodes.append(Node("pair_subtract", (0, 1)))
        transform = {"squared_euclidean": "square", "euclidean": "square",
                     "manhattan": "absolute", "chebyshev": "absolute"}[distance]
        nodes.append(Node(transform, (2,)))
        nodes.append(Node("max_features" if distance == "chebyshev" else "sum_features", (3,)))
        if distance == "euclidean":
            nodes.append(Node("sqrt_nonnegative", (len(nodes) - 1,)))
    score = len(nodes) - 1
    if update == "weighted_mean":
        nodes.append(Node("softmin", (score,), temperature))
        w = len(nodes) - 1
        assign = Graph(tuple(nodes + [Node("argmax", (w,))]))
        body = Graph(tuple(nodes + [Node(update, (0, w, 1))]))
    elif update in ("group_mean", "group_median"):
        nodes.append(Node("argmin", (score,)))
        assign = Graph(tuple(nodes))
        body = Graph(tuple(nodes + [Node(update, (0, len(nodes) - 1, 1))]))
    else:
        raise ValueError("Unknown update function")
    return Program(body, assign)
