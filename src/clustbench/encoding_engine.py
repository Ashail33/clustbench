"""Configurable, reversible typed algorithm encoding. No arbitrary code execution."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from types import MappingProxyType

import numpy as np

VERSION = "encoding-engine-v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class EncodingEngine:
    """Manifest is JSON; trusted native implementations are supplied separately.

    Graph format: inputs (type names), steps (call or typed literal), result
    (index into inputs followed by steps). Composite functions use that same
    graph format. User-defined numeric codes are stable within a manifest.
    """

    def __init__(self, manifest, native, validators=None):
        self._manifest = json.loads(canonical(manifest))
        self.native = MappingProxyType(dict(native))
        self.validators = MappingProxyType(dict(validators or {}))
        self._types = self._manifest["types"]
        self._ops = self._manifest["functions"]
        self._check_codes(self._types.values())
        self._check_codes(f["code"] for f in self._ops.values())
        self.type_names = {v: k for k, v in self._types.items()}
        self.op_names = {f["code"]: k for k, f in self._ops.items()}
        for name, f in self._ops.items():
            if any(t not in self._types for t in [*f["inputs"], f["output"]]):
                raise ValueError(f"Unknown type in {name}")
            if ("native" in f) == ("body" in f):
                raise ValueError("Exactly one native implementation or body required")
            if "native" in f and f["native"] not in self.native:
                raise ValueError(f"Missing implementation: {f['native']}")
            if "body" in f:
                if f["body"]["inputs"] != f["inputs"] or self.check(f["body"]) != f["output"]:
                    raise ValueError(f"Wrong composite signature: {name}")
        # Reject direct and indirect recursion before execution.
        visited = set()
        def visit(name, stack):
            if name in stack:
                raise ValueError("Recursive composite")
            if name in visited:
                return
            for s in self._ops[name].get("body", {}).get("steps", []):
                if "call" in s or "repeat" in s:
                    visit(s.get("call", s.get("repeat")), (*stack, name))
            visited.add(name)
        for name in self._ops:
            visit(name, ())
        self.digest = hashlib.sha256(canonical(self._manifest).encode()).hexdigest()

    @staticmethod
    def _check_codes(codes):
        codes = list(codes)
        if any(type(c) is not int or c <= 0 for c in codes) or len(set(codes)) != len(codes):
            raise ValueError("Codes must be unique positive integers")

    def manifest(self):
        return deepcopy(self._manifest)

    def extend(self, name, definition):
        """Return a new engine/version without mutating existing encodings."""
        if name in self._ops:
            raise ValueError("Function already defined")
        m = self.manifest()
        m["functions"][name] = definition
        return EncodingEngine(m, self.native, self.validators)

    def _value(self, kind, value):
        if kind in self.validators and not self.validators[kind](value):
            raise ValueError(f"Runtime type check failed: {kind}")

    def check(self, graph):
        if set(graph) != {"inputs", "steps", "result"}:
            raise ValueError("Invalid graph fields")
        types = list(graph["inputs"])
        if any(t not in self._types for t in types):
            raise ValueError("Unknown input type")
        for s in graph["steps"]:
            if "literal" in s:
                if set(s) != {"literal", "type"} or s["type"] not in self._types:
                    raise ValueError("Invalid literal")
                v = s["literal"]
                if type(v) not in (int, float, str, bool, type(None)):
                    raise ValueError("Only JSON scalar literals supported")
                canonical(v)
                self._value(s["type"], v)
                types.append(s["type"])
                continue
            repeat = "repeat" in s
            name = s.get("repeat") if repeat else s.get("call")
            fields = {"repeat", "args", "slot", "count"} if repeat else {"call", "args"}
            if set(s) != fields or name not in self._ops:
                raise ValueError("Unknown or malformed call")
            f = self._ops[name]
            args = s["args"]
            if any(type(i) is not int or not 0 <= i < len(types) for i in args):
                raise ValueError("Invalid or forward reference")
            if [types[i] for i in args] != f["inputs"]:
                raise ValueError(f"Type mismatch: {name}")
            if repeat:
                slot, count = s["slot"], s["count"]
                if (type(slot) is not int or not 0 <= slot < len(args)
                        or f["inputs"][slot] != f["output"]):
                    raise ValueError("Repeat state type mismatch")
                if type(count) is not int or not 1 <= count <= 1000:
                    raise ValueError("Repeat count must be 1..1000")
            types.append(f["output"])
        r = graph["result"]
        if type(r) is not int or not 0 <= r < len(types):
            raise ValueError("Invalid result reference")
        return types[r]

    def encode(self, graph):
        self.check(graph)
        return {"version": VERSION, "vocabulary": self.digest,
                "inputs": [self._types[t] for t in graph["inputs"]],
                "instructions": [[0, self._types[s["type"]], s["literal"]]
                                 if "literal" in s else
                                 [-1, self._ops[s["repeat"]]["code"], s["slot"], s["count"], *s["args"]]
                                 if "repeat" in s else [self._ops[s["call"]]["code"], *s["args"]]
                                 for s in graph["steps"]], "result": graph["result"]}

    def decode(self, packet):
        if packet["version"] != VERSION or packet["vocabulary"] != self.digest:
            raise ValueError("Vocabulary/version mismatch")
        steps = []
        for instruction in packet["instructions"]:
            if instruction[0] == 0:
                if len(instruction) != 3:
                    raise ValueError("Malformed literal instruction")
                steps.append({"type": self.type_names[instruction[1]], "literal": instruction[2]})
            elif instruction[0] == -1:
                steps.append({"repeat": self.op_names[instruction[1]], "slot": instruction[2],
                              "count": instruction[3], "args": instruction[4:]})
            else:
                steps.append({"call": self.op_names[instruction[0]], "args": instruction[1:]})
        graph = {"inputs": [self.type_names[t] for t in packet["inputs"]],
                 "steps": steps, "result": packet["result"]}
        self.check(graph)
        return graph

    def run(self, graph, *args, budget=1000):
        self.check(graph)
        if type(budget) is not int or budget <= 0:
            raise ValueError("Budget must be a positive integer")
        remaining = budget
        def execute(g, values):
            nonlocal remaining
            if len(values) != len(g["inputs"]):
                raise ValueError("Wrong argument count")
            values = list(values)
            for t, v in zip(g["inputs"], values):
                self._value(t, v)
            for s in g["steps"]:
                remaining -= 1
                if remaining < 0:
                    raise ValueError("Instruction budget exceeded")
                if "literal" in s:
                    values.append(s["literal"])
                    continue
                repeat = "repeat" in s
                f = self._ops[s.get("repeat") if repeat else s["call"]]
                argv = [values[i] for i in s["args"]]
                for iteration in range(s["count"] if repeat else 1):
                    if iteration:
                        remaining -= 1
                        if remaining < 0:
                            raise ValueError("Instruction budget exceeded")
                    result = self.native[f["native"]](*argv) if "native" in f else execute(f["body"], argv)
                    self._value(f["output"], result)
                    if repeat:
                        argv[s["slot"]] = result
                values.append(result)
            return values[g["result"]]
        return execute(graph, args)

    def describe(self, name, probes, summarize=None):
        """Structural contract plus configurable behavioural probe vectors."""
        f = self._ops[name]
        graph = {"inputs": f["inputs"], "steps": [{"call": name, "args": list(range(len(f["inputs"])))}],
                 "result": len(f["inputs"])}
        if summarize is None:
            def summarize(v):
                a = np.asarray(v, dtype=float)
                if not a.size or not np.isfinite(a).all():
                    raise ValueError("Empty or nonfinite probe output")
                return [float(a.mean()), float(a.std()), float(a.min()), float(a.max())]
        effects = [list(summarize(self.run(graph, *args))) for args in probes]
        if len({len(v) for v in effects}) > 1:
            raise ValueError("Probe summaries must share a dimension")
        if not np.isfinite(np.asarray(effects, dtype=float)).all():
            raise ValueError("Nonfinite probe signature")
        return {"signature": {"inputs": list(f["inputs"]), "output": f["output"]},
                "properties": deepcopy(f.get("properties", {})), "behaviour": effects}
