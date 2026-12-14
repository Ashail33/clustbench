# Operator representation learning (experimental v1)

## Hypothesis
A shared encoding of typed operations and sampled transition effects enables
generalization to operators withheld from policy training, unlike a fixed
categorical action head. This is a hypothesis, not a measured result.

## Representation
An operator is a typed, parameterized partial state transformation. Version 1
uses 16 structural features (read/write masks, parameter-kind counts and
prerequisites) plus 13 features per reference state (applicability, execution
success and 11 transition effects). Eight reference states give 120 features.
Names are not encoded. Probe order, seed and parameter defaults are part of
the versioned schema. Probes contain no target class labels.

The current effect vector describes pairwise co-assignment changes, noise,
cluster counts, relative geometry and centroid motion. It is not injective:
different functions can share a signature. Legacy primitives can swallow
exceptions, so successful execution is not always observable. Probe-based
effects do not prove equivalence, composability, or convergence. The existing
WARD_MERGE is nearest-centroid merging, not exact Ward linkage.

## Next stages
1. Define a typed expression graph for metric, neighborhood, reduction,
   aggregation, assignment, update, and conditional/iterative operators.
   Include parameter bindings, domain constraints, representation provenance,
   and invalidation of stale intermediate objects. Keep a separate executable
   interpreter; never decode an arbitrary vector as executable Python.
2. Collect counterfactual transitions from the same state across multiple
   legal operators and parameter settings. Isolate RNG and bookkeeping.
   Measure cost and quality on a fixed reference representation; inertia
   across embedding changes is not comparable, and trimming can game inertia.
3. Learn action-conditioned dynamics and value models, using shared scoring
   over candidate descriptors rather than a fixed eight-class head. Train
   with contrastive equivalence pairs and prediction of multiple transition
   effects, not solely expert imitation. Use typed grammar to constrain search.
4. Freeze operator-family and dataset-family holdouts before training.
   Compare ID-only, structural-only, behavioral-only, hybrid, random
   descriptors, fixed algorithm selection and budget-matched search.
   Hold out genuinely new implementations and compositions, not merely names.
   Score transition prediction, ranking, final ARI/NMI, stability, runtime,
   failure rate and performance across real datasets. Ground truth may be
   used for offline evaluation or explicitly supervised training, never
   supplied to inference.
5. Compare against hyper-heuristics, algorithm configuration, program
   synthesis and semantic program embeddings before claiming novelty.

## Usage
```python
from clustbench.operator_encoding import OPERATORS, encode_operator
vectors = {name: encode_operator(op) for name, op in OPERATORS.items()}
```

This branch adds an experimental descriptor and regression tests, not a
trained policy or a replacement for rl_pipeline. No performance gain has
yet been established.
