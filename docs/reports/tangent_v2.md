# Tangent Graph v2

14 December 2026

**Use v2 when planar data may contain winding paths or overlapping clouds.**
It improved on all three target problems. On five previously unused UCI
datasets the advantage appeared only after projection into two dimensions.
The original method remains available as `tangent_graph`.

## Fresh comparisons

The [implementation](../../src/clustbench/algorithms/tangent_graph_v2.py)
and [evaluation protocol](../../scripts/evaluate_tangent_v2.py) were fixed
in commit `d7009aa` before scoring the following cases. Scores are adjusted
Rand indices (ARI). Larger values indicate closer agreement with the
reference labels. All methods received the same features and target k.

### Synthetic challenges

Each row averages ten new seeds (9401–9410), with 360 and 240 points in
the two groups. Each input was rotated or reflected, translated and shuffled.
The challenge changes the winding rates, overlap and relative scales from
the original pilot. These are variations of known problems.

| Case | v1 | v2 | Spectral | Gaussian mixture | K-means | LMM |
|---|---:|---:|---:|---:|---:|---:|
| Spirals | 0.2438 | 0.7922 | 0.0687 | 0.0182 | 0.0156 | 0.0665 |
| Overlap | 0.6151 | 0.7835 | 0.7678 | 0.7857 | 0.7826 | 0.7830 |
| Unequal spread | 0.6597 | 0.9343 | 0.9125 | 0.9356 | 0.8024 | 0.8948 |
| Mean | 0.5062 | 0.8367 | 0.5830 | 0.5798 | 0.5335 | 0.5815 |

The winding detector activated on eight of ten spirals and scored at least
0.960 on each. It missed seeds 9409 and 9410, where a Gaussian mixture
scored near zero. We retained the original threshold. The standalone
Gaussian mixture narrowly led on overlap and unequal spread.

### Real datasets

The five linked UCI archives are outside the earlier Clustbench suites.
All rows were used. Each column was standardized, including for the input
to PCA. We evaluated full features first and separately evaluated the first
two principal components. The final class column was withheld from fitting.
The labels define evaluation classes, which need not form natural clusters.

| Dataset | Rows | Features | k | Full v1 | Full v2 | PCA v1 | PCA v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Seeds](https://archive.ics.uci.edu/dataset/236/seeds) | 210 | 7 | 3 | 0.7732 | 0.7732 | 0.6605 | 0.7815 |
| [Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication) | 1372 | 4 | 2 | 0.1443 | 0.1443 | 0.1502 | 0.1502 |
| [Vertebral Column, three classes](https://archive.ics.uci.edu/dataset/212/vertebral+column) | 310 | 6 | 3 | 0.2384 | 0.2384 | 0.2123 | 0.2432 |
| [Ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere) | 351 | 34 | 2 | 0.1040 | 0.1040 | -0.0271 | 0.0224 |
| [Sonar](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks) | 208 | 60 | 2 | -0.0044 | -0.0044 | -0.0014 | 0.0028 |
| Mean | | | | 0.2511 | 0.2511 | 0.1989 | 0.2400 |

Each mean weights datasets equally. The full-feature scores match because
v2 retained v1's partitioner on each dataset. A standalone Gaussian mixture
led on full features (0.3102). Spectral clustering led on PCA (0.2487).
The two representations share observations. These are five datasets with
one fixed shuffle each, so the results give limited evidence about transfer.
The [full table](tangent_v2.csv) includes each baseline, selected route,
rejection count and individual score.

## How v2 chooses a method

1. Preserve v1's optional diffuse-noise filter. Pass `detect_noise=False`
   for a foreground label on every observation.
2. On planar data, search for a shared angular rate as a function of radius.
   Multiplying the unwound angle by k aligns equally spaced spiral arms.
   Refine the centre and rate, then require a full turn, a strong circular
   moment and adequate membership in every arm. This assumes a common
   centre and roughly constant radial pitch.
3. For sufficiently supported data with at most eight features, compare
   spherical, shared and full covariance Gaussian mixtures by BIC. Thin
   planar neighbourhoods favour the graph. A large BIC improvement with
   an extra component also sends the input back to the graph, since bent
   arms can look like several adjacent clouds.
4. Otherwise use the original Tangent Graph rules. The two versions share
   the small-sample fallback and target cluster count checks.

## Development evidence

The [earlier pilot](adaptive_graph.md) identified the weak cases. Its
confirmation suite now counts as development data. On that suite the
spiral mean rose from 0.1511 to 0.9950, overlap from 0.8965 to 0.9397
and unequal spread from 0.9136 to 0.9776. Chevrons, parabolas and lobed
rings stayed at 1.0000. The mean across the earlier eight stress cases
rose from 0.8679 to 0.8900. All 140 demo and 35 existing OOD task scores
were unchanged.

## Reproduction

In the pinned research environment run from the repository root

```bash
python scripts/evaluate_tangent_v2.py --download --out runs/tangent_v2.csv
clustbench --config configs/benchmark.adaptive.yaml --out runs/adaptive
```

The first command verifies SHA-256 checksums before reading UCI archives
in `runs/uci`. Omit `--download` for cached runs. Two local passes produced
identical CSV files covering 730 fits. Some spectral fits warned about
disconnected graphs. Repetition checks numerical reproducibility, without
adding independent observations. Raw UCI records are excluded from Git.
