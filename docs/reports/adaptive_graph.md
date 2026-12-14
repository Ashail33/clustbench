# Adaptive graph clustering pilot

14 December 2026

**Try `adaptive_graph` on a mixed collection of small datasets. Try
`tangent_graph` when nearby curves should remain distinct.** Keep spectral
clustering as a baseline. On six reserved planar cases the tangent method
gained only 0.00165 mean adjusted Rand index (ARI) over spectral clustering.
Its entire lead came from one difficult shape.

## What changed

All three candidates use only the feature matrix and the requested number of
foreground clusters. No training table is required. They accept the same
`fit_predict(X, k)` interface as LMM and return the chosen method and number
of rejected points in `extra`.

- **Trimmed LMM** compares sorted tenth-neighbour distances. A gap above
  1.45 times the previous radius and twice the median can mark a diffuse tail
  as noise. LMM clusters the remaining observations.
- **Adaptive graph** adds a choice of partitioner. It uses Louvain on small,
  high-dimensional two-group problems and CF-weighted micro-clusters in one
  or two dimensions. When the leading principal component explains over
  75% of variation and there are more than four samples per dimension per
  cluster, it can use a full-covariance Gaussian mixture. LMM handles the rest.
- **Tangent graph** estimates a local direction at each planar observation.
  It penalises edges perpendicular to either endpoint's direction, then cuts
  a minimum spanning forest at costly edges that leave enough points on both
  sides. This helps avoid shortcuts between nearby curves. It falls back to
  the adaptive method for fragmented graphs or highly elongated planar data.
  For three to ten features it also checks whether two principal axes account
  for over 95% of the variance without one dominating, then uses CF-weighted
  micro-clusters on the original features.

The noise label is **-1** in addition to the requested foreground groups.
A genuine low-density group could be mistaken for noise. Use
`detect_noise=False` if every sample must be assigned. Small cores and
partitions that fail to produce the requested number of groups use K-means.
The exact neighbour search and repeated tree cuts target small to medium
problems. This pilot establishes no large-scale performance claim.

## Results

Mean ARI over tasks, five seeds per configuration. Higher is better.
Each column links to the complete paired scores. Averages are local reruns
of registry defaults, so they can differ from hosted leaderboard values.

| Method | [Development](adaptive_development.csv) | [Existing OOD](adaptive_unseen.csv) | [Stress](adaptive_validation.csv) | [Confirmation](adaptive_confirmation.csv) |
|---|---:|---:|---:|---:|
| Tasks | 140 | 35 | 40 | 30 |
| Adaptive graph | **0.8476** | 0.9021 | 0.6593 | 0.6802 |
| Tangent graph | 0.8421 | **0.9507** | **0.8679** | **0.8269** |
| Trimmed LMM | 0.7891 | 0.8910 | 0.7039 | 0.8176 |
| LMM | 0.7647 | 0.8561 | 0.6707 | 0.8176 |
| Spectral | 0.7634 | 0.8603 | 0.6866 | 0.8252 |
| Router v4 | 0.7606 | 0.7980 | 0.6364 | 0.7415 |
| LMM MCG dual | 0.7713 | 0.8942 | 0.6220 | 0.7454 |
| LMM MCG | 0.7622 | 0.9188 | 0.6190 | 0.7101 |
| MCG CF | 0.7608 | 0.9155 | 0.6206 | 0.6802 |
| MCG | 0.7437 | 0.8899 | 0.6341 | 0.7943 |

**How to read the splits.** Thresholds were developed on the paper demo
grid. Giving each of its 20 families equal weight yields 0.8266 for adaptive
graph and 0.8189 for tangent graph. Six of seven OOD generators also occur
in development. The first two candidates and the eight stress cases were
fixed at commit `8b2caf5`. Trimmed LMM led on those stress cases before
the tangent method was added. Seeing failures on elliptic shells and
sine tracks motivated the tangent method. Its first three columns are
development evidence. The six confirmation generators were set aside
for that method at commit `79d8642` and evaluated after fixing the CLI
split selector. The new cases are synthetic, some share random draws,
and all confirmation cases use two clusters in two dimensions.

**Noise sensitivity.** Conventional ARI treats noise as another group. On
the existing OOD split, removing true outliers before scoring yields
0.9506 for tangent graph and 0.9440 for MCG CF. On development, trimmed
LMM and LMM both round to 0.7923 on inliers. Most of the trimming gain
there reflects recovery of the outlier group. The CSV column `inliers`
uses all observations when no noise was injected. Predicted rejections
of genuine points still count in that score.

## Where the tangent method helps

| Confirmation case | Tangent graph | Spectral |
|---|---:|---:|
| Double spiral | 0.1511 | 0.0524 |
| Overlapping clouds | 0.8965 | 0.9409 |
| Unequal spread | 0.9136 | 0.9580 |
| Chevrons | 1.0000 | 1.0000 |
| Lobed rings | 1.0000 | 1.0000 |
| Parabolas | 1.0000 | 1.0000 |

Both methods struggled on double spirals. Excluding that case reverses
their order. The sample is too narrow for a general superiority claim.
A useful next test would reserve real datasets with unequal densities
and curved boundaries before changing these rules again.

## Verification

A second local run reproduced all 2,450 paired records across the four
suites to the nine decimal places stored in the CSVs, including inlier
scores and rejection counts. Some fits emitted solver convergence and
disconnected-graph warnings. A successful rerun checks repeatability on
this environment. It gives no extra independent evidence of accuracy.

## Reproduction

Use the repository's pinned research environment with Python 3.12 and
the default October router training archive. Leave router environment
overrides unset. The UCR loaders may need network access on the first run.
From the repository root run

```bash
python -m pip install -c requirements-research.txt -e '.[test,fast]'
clustbench --config configs/benchmark.adaptive.yaml --out runs/adaptive
for split in development unseen validation confirmation; do
  python scripts/evaluate_adaptive_graph.py "$split" "runs/adaptive/$split.csv"
done
```

The [evaluation script](../../scripts/evaluate_adaptive_graph.py) fits each
method to a fresh copy of the same input with one numerical thread and
excludes the evaluated family from router training. The configuration
identifier for YAML grids is the zero-based dataset entry and parameter
combination index. The [implementation](../../src/clustbench/algorithms/adaptive_graph.py)
contains the exact thresholds and fallbacks. The pilot leaves the October
archives, published papers and default benchmark unchanged.
