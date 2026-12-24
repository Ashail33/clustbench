# e-means

24 December 2026

**On the main benchmark, e-means performs like k-means.** It averages 0.651 ARI
and places 40th of 62 by average rank. The benchmark's tasks have at most 1,000
points and 10 clusters, so they do not test the large-k setting e-means targets.

## Main benchmark

The 140 tasks in `benchmark.paper.demo.yaml` (28 configurations, five seeds)
were run for e-means, k-means and mini-batch k-means. The other scores come from
the archived October results in `docs/data`. The k-means and mini-batch reruns
matched the archived ARI on all 140 tasks.

| Method | Mean ARI | Position by average rank | Against e-means (Holm) |
|---|---:|---:|---|
| Learned router v3 | 0.815 | 1 (tied) | better, p = 0.005 |
| LMM | 0.765 | 7 | better, p = 0.013 |
| Spectral | 0.764 | 8 | better, p = 0.031 |
| Gaussian mixture | 0.698 | 20 | no clear difference |
| K-means | 0.654 | 35 | no clear difference |
| Mini-batch k-means | 0.654 | 39 | no clear difference |
| **e-means** | **0.651** | **40** | |
| CLARANS | 0.534 | 56 | worse, p = 0.003 |
| DBSCAN | 0.093 | 61 | worse, p < 0.001 |

The tests are Wilcoxon signed-rank tests over the 28 configurations, corrected
for 61 comparisons. Of the 61 other methods, 11 are significantly better, 7 are
significantly worse and 43 show no clear difference. Like k-means, e-means fails
on curved shapes: 0.00 on circles and 0.25 on moons.

## Limits

- This is a re-implementation of the update in
  [arXiv:2611.09501](https://arxiv.org/abs/2611.09501). Batch and step sizes come
  from this project's own sweeps, not the paper's scaling laws.
- With so few points, each epoch is only one to four batches.
- Timings were taken on a different machine from the archive, so they are not
  compared with the other methods.
- `docs/data` is unchanged. It is the evidence for the October papers and the
  training table for the learned routers.

## Reproduce

```bash
clustbench --config configs/benchmark.paper.demo.yaml --out runs/paper_demo
```

Per-task scores are in [e_means.csv](e_means.csv).
