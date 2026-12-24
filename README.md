# Clustbench

A language-agnostic benchmark harness for clustering algorithms, with a
trajectory layer that captures every step of an iterative algorithm as a
`(state, action, cost, delta_cost)` record so the optimization process
itself can be modeled.

- Live dashboard: <https://ashail33.github.io/clustbench/>
- The bundled [dashboard data](docs/data/) contains 8,539 results from 61 algorithms across 20 dataset families.

## Why this exists

Clustering papers are notoriously hard to compare across. Different
authors report different metrics on different datasets at different
sample sizes with different hyperparameters, and almost nobody reports
runtime or memory in a way that's reproducible. Clustbench is the
boring infrastructure that fixes the lower half of that problem:

1. Generate **synthetic datasets with known ground truth** at sample
   sizes you control.
2. Run a registry of **clustering algorithms** — Python-native or any
   external executable that speaks a tiny JSON protocol — on the same
   data.
3. Capture **internal validity, external validity, and resource use**
   (wall time, memory delta, CPU time, I/O bytes) in a single tidy
   table per run.
4. Average matched seeds within each configuration, then compare methods
   with **average ranks, a Friedman test and adjusted pairwise tests**.

The non-boring half is what motivates the trajectory layer.

## The trajectory / state-action layer

Most clustering algorithms are presented as a black box that maps
`X → labels`. But the iterative ones — k-means, k-medoids / CLARANS,
mean shift, density-peaks, EM-GMM — are sequential decision processes:
at each step they pick an *action* (reassign points, swap a medoid, move
a centroid) from a *state* (current centroids / medoids / cluster
assignment) and see a *reward* (drop in the objective).

Clustbench instruments these algorithms so every step is a row in a
trajectory table:

| field         | example                              | role                          |
| ------------- | ------------------------------------ | ----------------------------- |
| `step_idx`    | 7                                    | action index                  |
| `state`       | `{"centroids": [[...], [...]]}`      | observation                   |
| `action`      | `{"type": "swap", "out": 17, "in": 42}` | action                     |
| `cost`        | `52414.57`                           | scalar objective              |
| `delta_cost`  | `-101.19`                            | reward signal                 |
| `accepted`    | `true`                               | whether the action was taken  |

Concatenate trajectories across many runs and the result is the raw
material for:

- **Latent state spaces** — autoencode or contrastively embed
  serialized states; trajectories become smooth curves in the latent
  space.
- **Value / policy models over `(state, action)`** — predict
  `delta_cost` from the action, then bias the search toward
  high-improvement actions instead of random sampling.
- **Algorithm meta-search** — once states and actions are in a common
  space, hybrids (run k-means EM until cost stabilizes, then switch to
  CLARANS-style swaps) become learnable.

This is the angle the project is being built around. Currently
**k-means** and **CLARANS** emit trajectories; the schema is generic
enough to plug any iterative algorithm into.

## Paper

**Maharaj, A. (2024). *Review of Big Data Clustering Methods*.** MEng
(Structured, Industrial Engineering) research assignment, Faculty of
Engineering, Stellenbosch University. Supervisor: Prof. A.P. Engelbrecht.

PDF: [`paper/clustering-review-maharaj-2024.pdf`](paper/clustering-review-maharaj-2024.pdf)

> In an era defined by the challenges of processing vast and complex
> datasets, the study delves into the evolving landscape of big data
> clustering. It introduces a novel taxonomy categorizing clustering
> models into four distinct groups, offering a roadmap for understanding
> their scalability and efficiency in the face of increasing data volume
> and complexity. […] Insights from this research highlighted the
> scalability and efficiency of models like parallel k-means and
> mini-batch k-means, both theoretically and empirically, marking them
> as exemplary for large-scale applications. Conversely, it unveiled
> the computational constraints of models like selective sampling-based
> scalable sparse subspace clustering (S⁵C) and purity-weighted
> consensus clustering (PWCC), showing their limitations in scaling to
> big data. […] It lays the foundation for a centralized database for
> clustering research, aiming to fill existing knowledge gaps and
> facilitate optimal model discovery tailored to specific needs and
> infrastructural capabilities.
>
> — Abstract

The paper's stated final contribution — *"a centralized database for
clustering research [...] to facilitate optimal model discovery"* — is
what this codebase makes operational. The trajectory layer extends that
contribution: rather than only comparing final outputs, clustbench now
captures the *process* each algorithm takes to reach those outputs, so
the next generation of meta-algorithms can learn from the search itself.

### Companion papers (2026)

- **Clustbench: A Reproducible, Trajectory-Instrumented, Self-Extending
  Benchmark for Clustering Algorithms**:
  [`paper/clustbench/clustbench.pdf`](paper/clustbench/clustbench.pdf)
- **Synthesising Clustering Algorithms from Benchmark Failure Modes**:
  [`paper/algorithms/algorithms.pdf`](paper/algorithms/algorithms.pdf)

Both papers analyse the October archive. See the December corrections,
LaTeX sources and reproduction instructions in [`paper/`](paper/README.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[test]'

# Tiny smoke run
clustbench --config configs/benchmark.sample.yaml --out runs/demo

# Larger sweep that populates the dashboard
clustbench --config configs/benchmark.paper.demo.yaml --out runs/dashboard
python scripts/build_site.py --run runs/dashboard --out docs/data
```

### Reproducible research runs

Use Python 3.12 in a fresh virtual environment for the pinned setup. The
companion inverse-pca dependency is pinned by commit in `pyproject.toml`.

```bash
python -m pip install -c requirements-research.txt -e '.[test,fast,rl]'
python -m pip check
python -m pytest -q
node --test tests/dashboard.test.cjs
```

Set `CLUSTBENCH_TEST_DOWNLOADS=1` to include the 20 Newsgroups download.
The `rl` extra installs PyTorch for the full dashboard run.

**Learned routers** use family holdout by default in the CLI. Each dataset
ID is excluded from training across every seed and setting, including
during warm-up. The manifest records the mode and training file hash.
Use `router_evaluation: in_distribution` only for comparisons that
intentionally allow overlap. For direct Python use, wrap training and
prediction in `with clustbench.training_data.hold_out(dataset_id):`.
These controls apply to future runs. The bundled results predate them.

**Stacked routers** v5 and v7 generate their own training labels by
evaluating the base routers in up to three family-disjoint inner folds.
The outer test family stays excluded. Fewer than two training families
trigger fallback. Historical results cannot establish performance under
this protocol.

**Comparisons** use the same complete tasks for average ranks, Friedman,
Nemenyi and paired Wilcoxon tests within each metric. Check
`n_complete_tasks` before comparing rankings. Duplicate scores are
averaged per task. A seed is eligible only when every configured algorithm
has a score. Eligible seeds are then averaged within each configuration,
which contributes one observation to the tests. Check `n_configurations`
for the effective sample size. Configuration means are rounded to 12
decimal places so browser and Python rankings treat numerical ties consistently. Holm correction covers all pairs before
the report selects comparisons to display. Bootstrap intervals and seed spread describe each
algorithm's available data. Undefined scores are missing, and unavailable
process I/O counters are left blank. Dunn sampling uses the task seed and
sets `dunn_approximate` when a cluster exceeds 2,000 observations.

After a run, `runs/demo/` contains:

| path                                              | what it is                                                                 |
| ------------------------------------------------- | -------------------------------------------------------------------------- |
| `manifest.json`                                   | the config, generation timestamp, Python/platform info                     |
| `results.parquet` / `results.csv`                 | one row per (algo, dataset, n, d, k, compactness, seed)                    |
| `attempts.json` | Per-task status for each algorithm. The manifest contains counts by algorithm. |
| `summary.json`                                    | average ranks per metric and Friedman χ² across algorithms                 |
| `artifacts/labels_<algo>__<task>.npy`             | predicted labels                                                           |
| `artifacts/metrics_<algo>__<task>.json`           | the full Record (Pydantic) for that run                                    |
| `artifacts/trajectory_<algo>__<task>.parquet`     | step-by-step trajectory (only for instrumented algorithms)                 |

## Configuration

A benchmark is defined by a YAML file. Cartesian product over every
list value gives the task grid.

```yaml
datasets:
  - id: blobs
    n_samples: [500, 2000]
    n_features: [8]
    k_targets: [3, 5]
    compactness: [0.5, 1.0]

algorithms:
  - name: kmeans
    kind: python
    entry: kmeans          # key in ALGO_REGISTRY
    params:
      max_iter: 100
      n_init: 3
  - name: clarans
    kind: python
    entry: clarans
    params:
      numlocal: 2
      maxneigh: 40
  - name: my_external
    kind: external
    entry: ./bin/run_my_algo   # any executable on PATH
    params:
      flavor: "fast"

seeds: [1, 2, 3]
```

`kind: external` invokes the executable via the JSON-over-stdin protocol
documented in `src/clustbench/runners/external_runner.py`.

## Algorithms

| name              | kind         | trajectory     | notes                                                                     |
| ----------------- | ------------ | -------------- | ------------------------------------------------------------------------- |
| `kmeans`          | python       | yes            | manual EM loop captures centroids per iteration                           |
| `minibatch_kmeans`| python (sklearn wrapper) | no | fast baseline                                                             |
| `e_means`         | python (custom) | no          | moving-average mini-batch k-means with centroid revival; [results](docs/reports/e_means.md) |
| `dbscan`          | python (sklearn wrapper) | no | density-based, ignores `k`                                                |
| `birch_algo`      | python (sklearn wrapper) | no | hierarchical                                                              |
| `clarans`         | python (custom) | yes         | k-medoids with random local search                                        |
| `consensus`       | python (meta)| no             | majority vote over a list of base algorithms                              |
| `parallel_kmeans` | python (custom) | yes         | Zhao 2009 MapReduce-style: per-iteration map/reduce via multiprocessing   |
| `pwcc`            | python (meta) | yes           | Alguliyev purity-weighted consensus; one step per base + final vote       |
| `s5c`             | python (custom) | yes         | Matsushima selective-sampling sparse subspace clustering (OMP + spectral) |
| `gmm`             | python (sklearn wrapper) | no | Gaussian-mixture EM                                                       |
| `agglomerative`   | python (sklearn wrapper) | no | hierarchical, Ward linkage by default                                     |
| `spectral`        | python (sklearn wrapper) | no | spectral clustering on a kNN affinity                                     |
| `meanshift`       | python (sklearn wrapper) | no | non-parametric in `k`; bandwidth auto-estimated                           |
| `optics`          | python (sklearn wrapper) | no | density-based, ignores `k`                                                |

To add one of your own, see `src/clustbench/algorithms/base.py` —
subclass `Algorithm`, decorate with `@register`, return an `AlgoResult`
(optionally with a `trajectory: list[Step]`).

## Datasets

| id       | generator                                           | knobs                                                |
| -------- | --------------------------------------------------- | ---------------------------------------------------- |
| `blobs`  | `sklearn.datasets.make_blobs`                       | n, d, k, compactness                                 |
| `mixed`  | `sklearn.datasets.make_classification`              | n, d, k, compactness                                 |
| `mdcgen` | MDCGen-style Gaussian mixture (Iglesias et al., 2019, reproduced) | n, d, k, compactness, **outliers**, **noise**, **density** |
| `moons`  | `sklearn.datasets.make_moons` (non-convex) | n, compactness (drives noise) |
| `circles`| `sklearn.datasets.make_circles` (concentric) | n, compactness (drives noise) |
| `anisotropic` | sheared blobs | n, d, k, compactness |

Add more in `src/clustbench/datasets.py` and register them in `DATASETS`.

### Recreating the paper experiments

`configs/benchmark.paper.yaml` is the full grid from Maharaj (2024)
(2 outliers × 3 noise × 3 clusters × 5 sizes × 3 features × 3 density
× 3 seeds × 4 algorithms — the same shape that hit Colab Pro+ limits in
the paper). `configs/benchmark.paper.demo.yaml` is a downsampled version
that fits the same shape into a couple of minutes:

```bash
clustbench --config configs/benchmark.paper.demo.yaml --out runs/paper_demo
python scripts/build_site.py --run runs/paper_demo --out docs/data
```

The four paper algorithms (one per taxonomy category) are now
in-tree: `parallel_kmeans` (parallel/distributed), `minibatch_kmeans`
(incremental), `pwcc` (ensemble), and `s5c` (sampling/partitioning).
All except minibatch emit trajectories, so the dashboard's trajectory
panel turns into a side-by-side view of how each category's search
process actually unfolds.

## Metrics

Computed by `src/clustbench/metrics.py:bundle_scores`:

- **External validity** (need ground truth): ARI, NMI
- **Internal validity**: silhouette, Davies-Bouldin
- **Custom shape metrics**: cluster compactness, cluster separation, Dunn index

Resource metrics from `psutil`: wall time, RSS delta, CPU user/system,
read/write bytes (where the platform supports it).

`results.csv` is flat: every metric is a top-level column, so a one-liner
in pandas / DuckDB / etc. gets you a leaderboard.

## Algorithm analysis

[`docs/ALGORITHM_ANALYSIS.md`](docs/ALGORITHM_ANALYSIS.md) breaks down
every registered algorithm against four questions: how does it scale,
how good is it on clean data, how does it handle outliers, and how well
does it adapt to different cluster shapes and `k`. The empirical
numbers come from `runs/paper_demo` and `runs/scaling`; the diagnosis
(*what's holding it back*) is the actionable line per algorithm — the
specific component that would need to change to lift the score.

## Experimental graph methods

Try `trimmed_lmm` for diffuse outliers, `adaptive_graph` for mixed data
or `tangent_graph_v2` for nearby curves and overlapping clouds. See the
[v2 evaluation on spirals and five UCI datasets](docs/reports/tangent_v2.md).
The original `tangent_graph` remains available. All four can return a noise label
of -1. Set `detect_noise: false` for a fixed foreground partition.
See the [paired comparison and limitations](docs/reports/adaptive_graph.md).

```bash
clustbench --config configs/benchmark.adaptive.yaml --out runs/adaptive
```

## How to use clustbench on your own data

The example below tries router v3. Compare it with a fixed baseline such
as LMM on data representative of your intended use. In the [October
study](paper/clustbench/clustbench.pdf), routers v3, v5 and v7 shared the
highest mean ARI (0.815 across 140 tasks and 61 methods). Related seeds
could enter training. Router v3 averaged 0.745 under family exclusion.
Its main-grid advantage over LMM did not survive correction for all
1,830 comparisons. The December benchmark uses stricter training splits.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from clustbench.algorithms.learned_router_v3 import Learned_router_v3

# 1. Load your data into a (n, d) float array.
X = np.load("my_features.npy")            # shape (n_samples, n_features)

# 2. Dispatch through the learned router.
res = Learned_router_v3().fit_predict(X, k=5)  # k = target cluster count
labels = res.labels                            # (n,) integer cluster ids

# 3. Inspect what the router did (extra["chose"]) and why (extra["fingerprint"]).
print("dispatched to:", res.extra["chose"])
print("fingerprint :", res.extra["fingerprint"])

# 4. Evaluate (silhouette internally, ARI vs ground truth externally) + plot.
sil = silhouette_score(X, labels)
XY = PCA(n_components=2).fit_transform(X)
plt.scatter(XY[:, 0], XY[:, 1], c=labels, s=8); plt.show()
```

`res.extra["chose"]` names the underlying algorithm the router dispatched
to (e.g. `gmm`, `spectral`, `meanshift_robust`); `res.extra["fingerprint"]`
is the 17-feature vector it built from your data (effective dim, k-means
convex-compression cv, DBSCAN density probe, etc.).

**If you don't know `k`.** Pass `k=None` and use a density-based algorithm
whose card in
[`src/clustbench/algorithm_cards.py`](src/clustbench/algorithm_cards.py)
has `handles_k_directly=False` — `dbscan_auto`, `optics`,
`meanshift_robust`, or `rapid` (which discovers `k` from a density
partition).

**If you trust the methodology, not the model.** The routers are trained on
this repo's benchmark grid (`docs/data/results.json`, or any table named by
`CLUSTBENCH_ROUTER_TRAINING`). To measure how they do on a family they have
not seen, run `python scripts/router_lofo.py`. To retrain on a
domain-specific benchmark, follow the recipe in
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md). A hands-on walkthrough lives at
[`notebooks/default_clustering.ipynb`](notebooks/default_clustering.ipynb).

## Methodology

[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) distills the v1 → v4
empirical-iteration loop into a transferable pattern: synthesise from
primitives that won on each axis, benchmark and identify the specific
new failure mode, ship a targeted fix as v2, dispatch between v1 and v2
in v3, then let a learned router (v4) discover the dispatch rule from
the benchmark data. Three honest caveats are documented at the end —
v2 doesn't always lift, v3 doesn't always help, and the learned router
needs held-out evaluation.

For honest generalisation testing, run the leave-one-dataset-family-out
evaluation (`scripts/router_lofo.py`) and the unseen benchmark
([`configs/benchmark.unseen.yaml`](configs/benchmark.unseen.yaml)). The
validity controls (post-hoc statistics, timing method, provenance, inlier
metrics) are listed in
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md#validity-controls).

## Dashboard

`docs/index.html` is a static, dependency-free dashboard (Chart.js from
CDN) that reads `docs/data/results.json` and `docs/data/trajectories.json`.
GitHub Pages serves it from the `/docs` folder on `master`.

Refresh after a new run:

```bash
python scripts/build_site.py --run runs/dashboard --out docs/data
git add docs/data && git commit -m "Refresh dashboard" && git push
```

Local preview:

```bash
python -m http.server 8000 --directory docs
```

## Project layout

```
clustbench/
├── README.md                       <- this file
├── pyproject.toml
├── configs/
│   ├── benchmark.sample.yaml       <- minimal smoke config
│   ├── benchmark.dashboard.yaml    <- minimal 4-algorithm smoke config
│   ├── benchmark.paper.yaml        <- full Maharaj 2024 grid
│   └── benchmark.paper.demo.yaml   <- 14-algo subset that backs the live dashboard
├── docs/
│   ├── index.html                  <- static dashboard
│   ├── data/                       <- JSON the dashboard fetches
│   ├── DATA_MODEL.md
│   ├── SCHEMA.md
│   └── README.md
├── scripts/
│   ├── build_site.py               <- run dir -> dashboard JSON
│   └── report_summary.py           <- matplotlib report from results.parquet
├── src/clustbench/
│   ├── __init__.py
│   ├── benchmark.py                <- core run loop + resource measurement
│   ├── cli/run.py                  <- `clustbench` CLI entrypoint
│   ├── datasets.py
│   ├── metrics.py
│   ├── schemas.py                  <- Pydantic models (Record, StepRecord, ...)
│   ├── consensus.py                <- consensus meta-algorithm
│   ├── algorithms/
│   │   ├── base.py                 <- Algorithm ABC, AlgoResult, Step, register()
│   │   ├── kmeans.py               <- instrumented EM loop
│   │   ├── clarans.py              <- instrumented local search
│   │   ├── minibatch_kmeans.py
│   │   ├── dbscan.py
│   │   └── birch.py
│   └── runners/
│       └── external_runner.py      <- JSON-over-stdin protocol
├── tests/
│   └── test_smoke.py               <- end-to-end smoke + registry coverage
└── notebooks/
    └── clustbench_test.ipynb
```

## Tests

```bash
pip install -e '.[test]'
pytest -q
```

Currently five tests: registry coverage, CLI end-to-end on a tiny
config, external-runner round-trip via a shebang-ed Python script, and
a ranks/Friedman sanity check.

## External algorithm protocol

Any executable can plug in by reading one JSON object from stdin:

```json
{
  "data_path":   "/abs/path/X.npy",
  "k":           5,
  "params":      {"flavor": "fast"},
  "artifacts_dir": "/abs/path/artifacts",
  "labels_path": "/abs/path/artifacts/labels_external_<entry>.npy"
}
```

…and writing the predicted integer labels to `labels_path` (NumPy
`.npy`). It may also print a JSON object to stdout:

```json
{"extra": {"inertia": 1234.5, "iters": 17}}
```

That's the entire protocol. See
`src/clustbench/runners/external_runner.py` and the round-trip test in
`tests/test_smoke.py`.

## Roadmap

- More instrumented algorithms (mean shift, GMM-EM, density-peaks)
- DuckDB view that joins `results.parquet` + every `trajectory_*.parquet`
- Latent-space trainer: autoencoder over serialized states + a
  `(state, action) → delta_cost` value model, with a notebook in
  `notebooks/`
- Real datasets adapter (UCI, OpenML)

## License

Add a license file when ready (likely MIT or BSD-3 to match the
scientific-Python ecosystem). Until then, the work is © Ashail Maharaj.

## Author

Ashail Maharaj — <https://github.com/Ashail33>

## Experimental recommendations and research figures

[Read the historical audit](docs/reports/historical/README.md) for the
runtime frontier, difficulty heatmap, critical difference chart and
family-held-out recommendation results. The prototype underperformed
always choosing LMM. It remains separate from the benchmark defaults.

```bash
python -m clustbench.recommend features.npy --k 4 --risk 0.25
python scripts/research_audit.py
```

The feature file must be a finite numeric matrix with one row per sample.
When evaluating a known dataset, supply its family with `--exclude`.
The recommendation uses geometry and historical scores. It does not fit
the candidate algorithms on your query. Use an editable checkout with
the bundled results or set `CLUSTBENCH_ROUTER_TRAINING` to a compatible
table. Real training datasets may require downloads.

The instrumented k-means variants now include their initialization at
step zero. Each subsequent update records the resulting centroids and
their assignment cost. The terminal cost and labels use the same centers.
Historical step counts predate this change.
