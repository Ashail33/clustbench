# Cosine-basis LMM (round 26, negative result)

LMM's Laplacian eigenvectors on curve-like manifolds are cosine modes along the curve (round 18). `lmm_cosine`
replaces the eigensolver with that closed form:
1. Run two Dijkstra sweeps on LMM's k-NN graph to find one end of each connected component.
2. Take the rank-normalised geodesic distance from that end as the coordinate t.
3. Use a basis of component indicators plus cos(pi j t).

`mode="auto"` keeps the cosine basis only when the largest component looks like a path: the 75th percentile of
(d(a,x) + d(x,b) - d(a,b)) / d(a,b) is at most 0.045, where a and b are its two ends. Otherwise it falls back to LMM's
eigenvectors. The threshold was fitted on 10 of the shapes families, so it is not validated.

Shapes benchmark (`configs/benchmark.cosine.yaml`, 60 tasks x 3 seeds, 1,260 runs, none hit the limits):

| algorithm | mean ARI | median time (s) |
|---|---|---|
| `lmm_mcg_dual` | 0.686 | 0.21 |
| `lmm_fast` | 0.667 | 0.06 |
| `spectral` | 0.665 | 0.06 |
| `lmm` | 0.659 | 0.07 |
| `lmm_cosine_auto` | 0.638 | 0.08 |
| `lmm_cosine` | 0.477 | 0.03 |

**Where it works.** On curve-like data it matches LMM at about a third of LMM's time: Swiss roll 0.75 vs 0.73, S-curve
0.80 vs 0.81, rings 0.80 vs 0.76, circles 1.00. This confirms the cosine-mode explanation.

**Where it fails.**
- One coordinate cannot order blobs, mixtures or real data, so the always-cosine version scores 0.477.
- Geodesic coordinates from 2-3 landmarks, or more cosine columns, are worse still (down to 0.22 on 10 families),
  because the coordinates are correlated, not orthogonal like eigenvectors.
- The path-excess switch misroutes some families (ts_trace -0.37, VariableDensityBridges -0.25, PowerLawStudentT
  -0.13). `lmm_cosine_auto` ends 0.021 below `lmm` (19 better / 33 worse, p = 0.043, uncorrected).
- It saves no time, because the extra Dijkstra sweep costs about what the eigensolver does at n = 2,000.

**Conclusion.** The explanation holds, but the shortcut does not pay. LMM's eigensolver adapts to any graph geometry,
and the k-NN graph, not the eigensolver, dominates LMM's cost.
