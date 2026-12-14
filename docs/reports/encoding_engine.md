# Algorithm Encoding Engine v1

A configurable typed intermediate representation for mathematical programs.
The vocabulary is a user-defined JSON manifest, not a fixed enumeration of
clustering algorithms. The manifest contains type codes, operation codes,
ordered input and output types, optional mathematical properties, and either
a versioned native implementation identifier or a graph of existing functions.

## Run

```bash
python -m clustbench.encoding_demo
pytest -q tests/test_encoding_engine.py
```

The example registers subtraction, absolute value, feature sum, argmin,
initialization and group median. It constructs Manhattan distance, assignment
and refinement as reusable composites. A complete program initializes
centers, repeats refinement 20 times and returns final assignments.

## Create a vocabulary

```python
from clustbench.encoding_engine import EncodingEngine

manifest = {
    "types": {"scalar": 1},
    "functions": {
        "multiply": {"code": 10, "inputs": ["scalar", "scalar"],
                     "output": "scalar", "native": "mul@1"}
    }
}
e = EncodingEngine(manifest, {"mul@1": lambda x, y: x*y})
square = {
    "code": 20, "inputs": ["scalar"], "output": "scalar",
    "body": {"inputs": ["scalar"],
             "steps": [{"call": "multiply", "args": [0, 0]}],
             "result": 1}
}
e = e.extend("square", square)
g = {"inputs": ["scalar"], "steps": [{"call": "square", "args": [0]}],
     "result": 1}
packet = e.encode(g)
assert e.decode(packet) == g
assert e.run(e.decode(packet), 3) == 9
print(e.describe("square", [(1,), (2,), (-3,)]))
```

Positive numeric opcodes are user-defined. 0 denotes a typed literal and
-1 denotes bounded repetition of a function, with an explicit feedback
argument slot. References are zero-based into the input list followed by
prior results. The packet carries the manifest SHA-256 digest; save the
manifest together with the packet and the trusted native implementation
versions. A changed manifest is intentionally incompatible with old packets.
The digest does not hash native code or validators; pin and verify them
separately. Native implementations are trusted Python callables, not
sandboxed. The instruction budget bounds interpreter calls, not native
time or memory. Static types are named roles; optional validators can check
values but no symbolic dimension or objective compatibility solver exists.

## Local verification

The standalone module was tested with eight regression tests, including
a full clustering loop that matched a direct NumPy implementation for one
seeded test matrix. The example separated two simple synthetic clouds,
30 points each. This establishes execution and round-trip feasibility,
not improved clustering performance or scientific novelty.

## Research next steps

Define a corpus of primitive-level mathematical signatures and probe sets.
Add domain/codomain constraints, symbolic dimensions, permutation and
scale equivariance tests, normalized behavioral vectors with uncertainty,
typed conditional and convergence-controlled loops, and an algorithm
generator with constrained graph decoding. Evaluate on held-out function
families and datasets, using equal compute budgets and comparisons against
symbolic search and random valid composition. A learned continuous
representation should predict function behavior and compatibility;
it should not replace the exact executable graph or vocabulary.
