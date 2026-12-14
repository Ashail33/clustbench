import numpy as np
import pytest
from clustbench.encoding_engine import EncodingEngine


def demo():
    manifest = {"types": {"points": 2, "centers": 3, "delta": 5, "scores": 7, "labels": 11},
                "functions": {
                    "subtract": {"code": 10, "inputs": ["points", "centers"], "output": "delta", "native": "subtract@1"},
                    "absolute": {"code": 20, "inputs": ["delta"], "output": "delta", "native": "abs@1"},
                    "square": {"code": 30, "inputs": ["delta"], "output": "delta", "native": "square@1"},
                    "sum": {"code": 40, "inputs": ["delta"], "output": "scores", "native": "sum@1"},
                    "nearest": {"code": 50, "inputs": ["scores"], "output": "labels", "native": "argmin@1"},
                }}
    native = {"subtract@1": lambda x, c: x[:, None, :] - c[None, :, :], "abs@1": np.abs,
              "square@1": np.square, "sum@1": lambda d: d.sum(axis=2), "argmin@1": lambda d: d.argmin(axis=1)}
    eng = EncodingEngine(manifest, native)
    body = {"inputs": ["points", "centers"], "steps": [{"call": "subtract", "args": [0, 1]},
            {"call": "absolute", "args": [2]}, {"call": "sum", "args": [3]}], "result": 4}
    eng = eng.extend("manhattan", {"code": 61, "inputs": body["inputs"], "output": "scores", "body": body})
    graph = {"inputs": ["points", "centers"], "steps": [{"call": "manhattan", "args": [0, 1]},
             {"call": "nearest", "args": [2]}], "result": 3}
    return eng, graph


def test_exact_roundtrip_and_execution():
    eng, graph = demo()
    packet = eng.encode(graph)
    assert packet["instructions"] == [[61, 0, 1], [50, 2]]
    assert eng.decode(packet) == graph
    x = np.array([[0., 1.], [3., 3.], [2., 0.]])
    c = np.array([[0., 0.], [3., 3.]])
    np.testing.assert_array_equal(eng.run(eng.decode(packet), x, c), [0, 1, 0])


def test_custom_function_fingerprint():
    eng, _ = demo()
    p = [(np.array([[1., 2.]]), np.array([[0., 0.], [2., 2.]]))]
    result = eng.describe("manhattan", p)
    assert result["behaviour"] == [[2., 1., 1., 3.]]


def test_wrong_type_and_budget():
    eng, graph = demo()
    bad = {**graph, "steps": [{"call": "nearest", "args": [0]}], "result": 2}
    with pytest.raises(ValueError, match="Type mismatch"):
        eng.encode(bad)
    with pytest.raises(ValueError, match="budget"):
        eng.run(graph, np.ones((2, 2)), np.ones((2, 2)), budget=2)


def test_new_vocabulary_rejects_old_packet():
    eng, graph = demo()
    m = eng.manifest()
    m["functions"]["nearest"]["code"] = 100
    new = EncodingEngine(m, eng.native)
    with pytest.raises(ValueError, match="Vocabulary"):
        new.decode(eng.encode(graph))


def test_recursive_composite_rejected():
    eng, _ = demo()
    with pytest.raises(ValueError, match="Recursive"):
        eng.extend("loop", {"code": 99, "inputs": ["scores"], "output": "scores", "body": {
            "inputs": ["scores"], "steps": [{"call": "loop", "args": [0]}], "result": 1}})


def test_parameter_literal_and_validator():
    e = EncodingEngine({"types": {"scalar": 1}, "functions": {"multiply": {"code": 2,
        "inputs": ["scalar", "scalar"], "output": "scalar", "native": "mul@1"}}},
        {"mul@1": lambda a, b: a*b}, {"scalar": lambda x: type(x) in (float, int)})
    g = {"inputs": ["scalar"], "steps": [{"literal": 3.5, "type": "scalar"},
        {"call": "multiply", "args": [0, 1]}], "result": 2}
    assert e.run(e.decode(e.encode(g)), 2) == 7
    with pytest.raises(ValueError, match="Runtime type"):
        e.run(g, "2")


def test_encoded_repeat():
    e = EncodingEngine({"types": {"scalar": 1}, "functions": {"increment": {"code": 8,
        "inputs": ["scalar"], "output": "scalar", "native": "inc@1"}}}, {"inc@1": lambda x: x+1})
    g = {"inputs": ["scalar"], "steps": [{"repeat": "increment", "args": [0], "slot": 0, "count": 5}], "result": 1}
    packet = e.encode(g)
    assert packet["instructions"] == [[-1, 8, 0, 5, 0]]
    assert e.run(e.decode(packet), 2) == 7
    with pytest.raises(ValueError, match="budget"):
        e.run(g, 0, budget=4)


def test_full_clustering_program_matches_direct_implementation():
    from clustbench.encoding_demo import build_demo
    e, g = build_demo()
    x = np.random.default_rng(42).normal(size=(50, 3))
    c = x[np.random.default_rng(7).choice(len(x), 3, replace=False)].copy()
    for _ in range(20):
        labels = np.abs(x[:, None] - c).sum(axis=2).argmin(axis=1)
        for i in range(3):
            if np.any(labels == i):
                c[i] = np.median(x[labels == i], axis=0)
    expected = np.abs(x[:, None] - c).sum(axis=2).argmin(axis=1)
    np.testing.assert_array_equal(e.run(e.decode(e.encode(g)), x, 3, 7), expected)
