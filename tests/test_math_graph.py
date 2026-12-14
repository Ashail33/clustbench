import numpy as np
import pytest

from clustbench.math_graph import Graph, Node, Program, PRIMITIVES, centroid_program
from clustbench.primitive_fingerprint import primitive_fingerprint, encode_with_behaviour


def test_distance_compositions_match_reference():
    x = np.array([[0., 1.], [3., 4.], [-1., 2.]])
    c = np.array([[1., 0.], [2., 2.]])
    dif = x[:, None, :] - c[None, :, :]
    for name, reference in (
        ("squared_euclidean", (dif ** 2).sum(axis=2)),
        ("euclidean", np.linalg.norm(dif, axis=2)),
        ("manhattan", np.abs(dif).sum(axis=2)),
        ("chebyshev", np.abs(dif).max(axis=2)),
    ):
        graph = Graph(centroid_program(name).assign.nodes[:-1])
        np.testing.assert_allclose(graph.evaluate(x, c, "score"), reference)


@pytest.mark.parametrize("distance", ["squared_euclidean", "euclidean", "manhattan",
                                      "chebyshev", "cosine"])
@pytest.mark.parametrize("update", ["group_mean", "group_median", "weighted_mean"])
def test_custom_program_round_trip(distance, update):
    program = centroid_program(distance, update, temperature=.7)
    serialized = program.serialize()
    decoded = Program.deserialize(serialized)
    assert decoded == program
    assert decoded.serialize() == serialized
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 3))
    np.testing.assert_array_equal(program.fit_predict(x, 3, 5),
                                  decoded.fit_predict(x, 3, 5))


def test_invalid_compositions_are_rejected():
    with pytest.raises(ValueError, match="Type mismatch"):
        Graph((Node("x"), Node("argmin", (0,)))).validate("labels")
    with pytest.raises(ValueError, match="earlier nodes"):
        Graph((Node("square", (0,)),)).validate("difference")
    with pytest.raises(ValueError, match="Temperature"):
        Graph((Node("x"), Node("c"), Node("cosine_distance", (0, 1)),
               Node("softmin", (2,), 0))).validate("weights")


def test_primitive_encodings_include_distinct_behaviour():
    for name, p in PRIMITIVES.items():
        v = primitive_fingerprint(name, .7 if p.parameter else None)
        assert v.shape == (48,)
        assert np.isfinite(v).all()
    assert not np.allclose(primitive_fingerprint("square"), primitive_fingerprint("absolute"))
    assert not np.allclose(primitive_fingerprint("softmin", .5),
                           primitive_fingerprint("softmin", 2.))


def test_edges_preserve_input_roles():
    graph = centroid_program("manhattan", "group_median").update
    encoded = encode_with_behaviour(graph, "centers")
    assert encoded["features"].shape[0] == len(graph.nodes)
    np.testing.assert_array_equal(encoded["edges"][-3:],
                                  [[0, 6, 0], [5, 6, 1], [1, 6, 2]])
    assert np.isfinite(encoded["features"]).all()
