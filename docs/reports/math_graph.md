# Compositional mathematical graph v1

The prior operator descriptor represents eight coarse state transitions.
This experiment adds a lower layer: 13 typed mathematical primitives with
ordered arguments, explicit parameter values, structural properties and
48-dimensional sampled behavioral signatures. Each primitive occurrence is
a graph node. Directed edges encode data dependency and argument position.
The exact, versioned JSON graph is reversible; neural features are not a
substitute for the executable graph. The registry is closed and execution
is bounded. There is no arbitrary Python generation.

Example: pair_subtract -> absolute -> sum_features -> argmin -> group_median.
This reconstructs a coordinatewise k-medians-style loop with sampled
initial centers and fixed convergence rules. Replacing absolute with square
and group_median with group_mean yields a Lloyd-style k-means loop.
Softmin and weighted_mean give a soft centroid variant (not EM-GMM).
Five distance graphs and three update rules yield 15 candidate
compositions; not all pairings have a consistent objective or convergence
guarantee, and none is claimed novel.

```python
from clustbench.math_graph import centroid_program, Program
from clustbench.primitive_fingerprint import encode_with_behaviour

p = centroid_program("manhattan", "group_median")
serialized = p.serialize()
labels = Program.deserialize(serialized).fit_predict(X, k=3, seed=7)
graph_data = encode_with_behaviour(p.update, "centers")
```

## Limitations
Primitive type roles currently describe dense center-based arrays. The
initializer and loop are fixed choices, represented explicitly but not
yet decomposed into their own expression graphs. No graph adjacency,
eigendecomposition, density, split/merge, branching, symbolic shape
inference, formal objective compatibility or learned synthesis yet.
The behavioral fingerprints use six toy interventions and scalar
summaries. They cannot establish equivalence; raw coordinate effects may
be sensitive to permutations and rotations. The per-array element guard
does not guarantee an aggregate memory or wall-time budget.
No performance claims have been established.

## Research direction
Extend the grammar to first-class metrics, graph operators, probability
distributions, higher-order map/reduce and typed control-flow nodes.
Represent domain and codomain constraints, mathematical invariants and
objective compatibility. Use graph encoders and a grammar-constrained
decoder to generate valid programs, then run them through ClustBench under
equal budgets. Hold out both operator families and dataset families.
Compare learned embeddings against fixed categorical, symbolic search,
random valid composition, and established hyper-heuristics. Evaluate
exact round-trip, graph execution validity, transfer, cost and clustering
quality separately.
