# Every algorithm on every dataset

Mean ARI over tasks and seeds. Runs that hit the 120 s / 3 GB limit count as ARI 0
(the DNF column says how many). Rank is within the group. The overview averages over
tasks; the per-group tables below average the family means, so families with more
tasks (rings and spirals at two k) weigh less there and the two can differ slightly.

## Overview (mean ARI per group)

| rank | algorithm | all | non-convex shapes | mixtures | density / imbalance / outliers | convex blobs | real data | other synthetic | DNF | median time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `lmm_mcg_dual` | 0.686 | 0.833 (1) | 0.757 (4) | 0.670 (1) | 0.769 (4) | 0.374 (1) | 0.993 (6) | 0 | 0.21 |
| 2 | `lmm_fast` | 0.667 | 0.765 (3) | 0.788 (1) | 0.640 (4) | 0.770 (2) | 0.359 (3) | 1.000 (5) | 0 | 0.06 |
| 3 | `spectral` | 0.665 | 0.776 (2) | 0.779 (3) | 0.661 (2) | 0.753 (5) | 0.345 (4) | 1.000 (4) | 0 | 0.06 |
| 4 | `lmm` | 0.659 | 0.738 (5) | 0.787 (2) | 0.639 (5) | 0.769 (3) | 0.359 (2) | 1.000 (2) | 0 | 0.07 |
| 5 | `lmm_cosine_auto` | 0.638 | 0.746 (4) | 0.719 (5) | 0.636 (6) | 0.741 (6) | 0.336 (5) | 1.000 (3) | 0 | 0.08 |
| 6 | `kmeans` | 0.508 | 0.244 (7) | 0.692 (6) | 0.657 (3) | 0.787 (1) | 0.336 (6) | 1.000 (1) | 0 | 0.02 |
| 7 | `lmm_cosine` | 0.477 | 0.668 (6) | 0.466 (7) | 0.416 (7) | 0.592 (7) | 0.206 (7) | 0.693 (7) | 0 | 0.03 |

## non-convex shapes

| rank | algorithm | mean | moons | circles | rings | spiral | s_curve | swiss_roll |
|---|---|---|---|---|---|---|---|---|
| 1 | `lmm_mcg_dual` | 0.832 | 0.82 | 1.00 | 0.82 | 0.85 | 0.79 | 0.72 |
| 2 | `spectral` | 0.789 | 0.79 | 1.00 | 0.87 | 0.61 | 0.76 | 0.70 |
| 3 | `lmm_fast` | 0.785 | 0.76 | 1.00 | 0.80 | 0.61 | 0.81 | 0.73 |
| 4 | `lmm_cosine_auto` | 0.771 | 0.74 | 1.00 | 0.80 | 0.54 | 0.80 | 0.75 |
| 5 | `lmm` | 0.768 | 0.76 | 1.00 | 0.76 | 0.54 | 0.81 | 0.73 |
| 6 | `lmm_cosine` | 0.695 | 0.44 | 1.00 | 0.69 | 0.48 | 0.80 | 0.77 |
| 7 | `kmeans` | 0.274 | 0.26 | -0.00 | 0.14 | 0.17 | 0.87 | 0.20 |

## mixtures

| rank | algorithm | mean | mixed_shapes | mixed | VariableDensityBridges | hierarchical_nested | heavy_tailed_mixture | PowerLawStudentT |
|---|---|---|---|---|---|---|---|---|
| 1 | `lmm_fast` | 0.788 | 1.00 | 0.39 | 0.90 | 0.75 | 0.82 | 0.86 |
| 2 | `lmm` | 0.787 | 1.00 | 0.39 | 0.90 | 0.75 | 0.82 | 0.87 |
| 3 | `spectral` | 0.779 | 0.95 | 0.38 | 0.90 | 0.74 | 0.82 | 0.88 |
| 4 | `lmm_mcg_dual` | 0.757 | 1.00 | 0.47 | 0.77 | 0.72 | 0.71 | 0.87 |
| 5 | `lmm_cosine_auto` | 0.719 | 0.95 | 0.41 | 0.66 | 0.74 | 0.82 | 0.73 |
| 6 | `kmeans` | 0.692 | 0.72 | 0.34 | 0.68 | 0.69 | 0.79 | 0.93 |
| 7 | `lmm_cosine` | 0.466 | 0.90 | 0.20 | 0.65 | 0.36 | 0.33 | 0.36 |

## density / imbalance / outliers

| rank | algorithm | mean | varying_density | imbalanced | imbalanced_blobs | extreme_outliers |
|---|---|---|---|---|---|---|
| 1 | `lmm_mcg_dual` | 0.670 | 0.72 | 0.57 | 0.79 | 0.60 |
| 2 | `spectral` | 0.661 | 0.73 | 0.54 | 0.78 | 0.60 |
| 3 | `kmeans` | 0.657 | 0.80 | 0.50 | 0.73 | 0.60 |
| 4 | `lmm_fast` | 0.640 | 0.73 | 0.49 | 0.74 | 0.60 |
| 5 | `lmm` | 0.639 | 0.73 | 0.49 | 0.74 | 0.60 |
| 6 | `lmm_cosine_auto` | 0.636 | 0.73 | 0.48 | 0.74 | 0.60 |
| 7 | `lmm_cosine` | 0.416 | 0.66 | 0.39 | 0.32 | 0.29 |

## convex blobs

| rank | algorithm | mean | blobs | anisotropic | mdcgen | inverse_pca |
|---|---|---|---|---|---|---|
| 1 | `kmeans` | 0.787 | 0.98 | 0.96 | 0.60 | 0.61 |
| 2 | `lmm_fast` | 0.770 | 0.98 | 0.95 | 0.60 | 0.56 |
| 3 | `lmm` | 0.769 | 0.98 | 0.94 | 0.60 | 0.56 |
| 4 | `lmm_mcg_dual` | 0.769 | 0.98 | 0.92 | 0.60 | 0.58 |
| 5 | `spectral` | 0.753 | 0.98 | 0.88 | 0.60 | 0.56 |
| 6 | `lmm_cosine_auto` | 0.741 | 0.96 | 0.90 | 0.60 | 0.50 |
| 7 | `lmm_cosine` | 0.592 | 0.87 | 0.86 | 0.29 | 0.35 |

## real data

| rank | algorithm | mean | iris | wine | breast_cancer | digits | ecoli | glass | yeast | vehicle | segment | olivetti_faces | text20news | ts_ecg200 | ts_trace | graph_karate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `lmm_mcg_dual` | 0.374 | 0.72 | 0.33 | 0.52 | 0.77 | 0.58 | 0.23 | 0.14 | 0.13 | 0.38 | 0.40 | 0.10 | 0.20 | 0.67 | 0.06 |
| 2 | `lmm` | 0.359 | 0.74 | 0.41 | 0.42 | 0.75 | 0.50 | 0.18 | 0.14 | 0.13 | 0.44 | 0.40 | 0.13 | 0.20 | 0.61 | -0.03 |
| 3 | `lmm_fast` | 0.359 | 0.74 | 0.40 | 0.42 | 0.75 | 0.50 | 0.18 | 0.14 | 0.13 | 0.44 | 0.41 | 0.13 | 0.20 | 0.61 | -0.03 |
| 4 | `spectral` | 0.345 | 0.76 | 0.36 | 0.42 | 0.76 | 0.50 | 0.14 | 0.15 | 0.14 | 0.39 | 0.38 | 0.03 | 0.19 | 0.64 | -0.02 |
| 5 | `lmm_cosine_auto` | 0.336 | 0.74 | 0.41 | 0.46 | 0.75 | 0.50 | 0.18 | 0.14 | 0.12 | 0.44 | 0.41 | 0.13 | 0.20 | 0.25 | -0.03 |
| 6 | `kmeans` | 0.336 | 0.73 | 0.36 | 0.49 | 0.61 | 0.52 | 0.26 | 0.13 | 0.12 | 0.53 | 0.32 | 0.05 | 0.19 | 0.38 | -0.01 |
| 7 | `lmm_cosine` | 0.206 | 0.55 | 0.41 | 0.46 | 0.18 | 0.24 | 0.08 | 0.03 | 0.12 | 0.30 | 0.08 | 0.00 | 0.02 | 0.25 | 0.14 |

## other synthetic

| rank | algorithm | mean | graph_sbm | ts_synth |
|---|---|---|---|---|
| 1 | `kmeans` | 1.000 | 1.00 | 1.00 |
| 2 | `lmm` | 1.000 | 1.00 | 1.00 |
| 3 | `lmm_cosine_auto` | 1.000 | 1.00 | 1.00 |
| 4 | `spectral` | 1.000 | 1.00 | 1.00 |
| 5 | `lmm_fast` | 1.000 | 1.00 | 1.00 |
| 6 | `lmm_mcg_dual` | 0.993 | 0.99 | 1.00 |
| 7 | `lmm_cosine` | 0.693 | 0.57 | 0.81 |
