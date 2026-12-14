"""Regression tests for the experimental encoding (no model training)."""
import numpy as np

from clustbench.operator_encoding import (
    EFFECT_NAMES, OPERATORS, Operator, candidate_features, default_probes,
    encode_operator, transition_vector,
)


def test_all_operators_have_finite_fixed_length_encoding():
    probes = default_probes()
    vectors = [encode_operator(op, probes) for op in OPERATORS.values()]
    assert len({v.shape for v in vectors}) == 1
    assert np.isfinite(np.stack(vectors)).all()
    assert len({v.tobytes() for v in vectors}) == len(vectors)


def test_label_renaming_does_not_change_effect():
    s = default_probes()[1].state
    renamed = s.replace(labels=np.where(s.labels == 0, 7, 3))
    np.testing.assert_allclose(transition_vector(s, s), transition_vector(s, renamed))


def test_operator_name_is_not_encoded():
    op = OPERATORS["assign_to_centers"]
    alias = Operator("unseen_alias", op.fn, op.reads, op.writes,
                     op.parameters, op.requires_centers, op.requires_partition)
    probes = default_probes()
    np.testing.assert_allclose(encode_operator(op, probes), encode_operator(alias, probes))


def test_inapplicable_is_not_successful_noop():
    op = OPERATORS["assign_to_centers"]
    probe = default_probes()[0]
    vector = encode_operator(op, [probe])
    tail = vector[-(len(EFFECT_NAMES) + 2):]
    assert tail[0] == tail[1] == 0
    noop = Operator("noop", lambda s, p: s, (), ())
    v = encode_operator(noop, [probe])
    assert v[-(len(EFFECT_NAMES) + 2)] == 1
    assert v[-(len(EFFECT_NAMES) + 1)] == 1


def test_probes_are_not_mutated():
    probes = default_probes()
    before = [(p.state.embedding.copy(), p.state.labels.copy()) for p in probes]
    for op in OPERATORS.values():
        encode_operator(op, probes)
    for probe, (x, y) in zip(probes, before):
        np.testing.assert_array_equal(probe.state.embedding, x)
        np.testing.assert_array_equal(probe.state.labels, y)


def test_candidate_features_include_state_and_action():
    s = default_probes()[1].state
    v = encode_operator(OPERATORS["update_centers"])
    features = candidate_features(s, v)
    np.testing.assert_allclose(features[-len(v):], v)
    assert len(features) == len(s.to_features()) + len(v)
