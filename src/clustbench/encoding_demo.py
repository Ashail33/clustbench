"""Define our own codebook and synthesize a complete clustering program."""
import json
import numpy as np
from .encoding_engine import EncodingEngine


def build_demo():
    types = {"points": 2, "centers": 3, "delta": 5, "scores": 7,
             "labels": 11, "count": 13, "seed": 17}
    native = {
        "subtract@1": lambda x, c: x[:, None, :] - c[None, :, :],
        "abs@1": np.abs,
        "sum@1": lambda d: d.sum(axis=2),
        "argmin@1": lambda d: d.argmin(axis=1),
        "initialize@1": lambda x, k, seed: x[np.random.default_rng(seed).choice(len(x), k, replace=False)].copy(),
    }

    def median(x, labels, centers):
        out = centers.copy()
        for i in range(len(centers)):
            if np.any(labels == i):
                out[i] = np.median(x[labels == i], axis=0)
        return out

    native["median@1"] = median
    specs = [
        ("subtract", 10, ["points", "centers"], "delta", "subtract@1"),
        ("absolute", 20, ["delta"], "delta", "abs@1"),
        ("sum", 40, ["delta"], "scores", "sum@1"),
        ("nearest", 50, ["scores"], "labels", "argmin@1"),
        ("initialize", 70, ["points", "count", "seed"], "centers", "initialize@1"),
        ("median", 80, ["points", "labels", "centers"], "centers", "median@1"),
    ]
    functions = {name: {"code": code, "inputs": inputs, "output": output, "native": native_id}
                 for name, code, inputs, output, native_id in specs}
    def call(name, *args):
        return {"call": name, "args": list(args)}

    def composite(code, output, steps):
        body = {"inputs": ["points", "centers"], "steps": steps, "result": 1 + len(steps)}
        return {"code": code, "inputs": body["inputs"], "output": output, "body": body}

    eng = EncodingEngine({"types": types, "functions": functions}, native)
    eng = eng.extend("manhattan", composite(61, "scores", [call("subtract", 0, 1), call("absolute", 2), call("sum", 3)]))
    eng = eng.extend("assign", composite(62, "labels", [call("manhattan", 0, 1), call("nearest", 2)]))
    eng = eng.extend("refine", composite(63, "centers", [call("assign", 0, 1), call("median", 0, 2, 1)]))
    graph = {"inputs": ["points", "count", "seed"], "steps": [call("initialize", 0, 1, 2),
             {"repeat": "refine", "args": [0, 3], "slot": 1, "count": 20},
             call("assign", 0, 4)], "result": 5}
    return eng, graph


if __name__ == "__main__":
    eng, graph = build_demo()
    rng = np.random.default_rng(42)
    x = np.concatenate([rng.normal(loc=(-4., 0.), scale=.3, size=(30, 2)),
                        rng.normal(loc=(4., 0.), scale=.3, size=(30, 2))])
    packet = eng.encode(graph)
    recovered = eng.decode(json.loads(json.dumps(packet)))
    labels = eng.run(recovered, x, 2, 7)
    print(json.dumps(packet, indent=2))
    print("Cluster sizes:", np.bincount(labels).tolist())
    print("Exact graph round trip:", recovered == graph)
    print("Separated test clouds:", len(set(labels[:30])) == len(set(labels[30:])) == 1 and labels[0] != labels[-1])
