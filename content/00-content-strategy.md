# clustbench content strategy

A 7-part series for Medium (long-form canon) syndicated to LinkedIn
(hooks + distribution). Each Medium article spawns 2–4 LinkedIn posts:
write once, atomize once.

## Core thesis
"I turned my master's thesis on clustering into a living benchmark that
builds, breaks, and routes between 61 algorithms, then tried to teach
an RL agent to cluster from scratch."

The credibility comes from the honest negative results, not the wins.

## The series
1. `01-the-setup.md`: paper → reproducible benchmark
2. `02-where-algorithms-break.md`: per-family bottleneck reference
3. `03-synthesizing-algorithms.md`: composing new methods from analysis
4. `04-the-learned-router.md`: meta-learning algorithm selection
5. `05-my-best-model-overfit.md`: the OOD humility post, including the broken-test correction (viral candidate)
6. `06-teaching-an-rl-agent-to-cluster.md`: Framing C / rl_pipeline
7. `07-lessons-building-a-self-extending-benchmark.md`: capstone

`linkedin-posts.md` holds the atomized hooks for each article.

## Cadence
- Medium: 1 deep post / 1–2 weeks, in series order.
- LinkedIn: 2–3 posts / week, drawn from the current Medium piece.
- Publish Medium then syndicate the link same morning (LinkedIn +
  r/MachineLearning `[P]` tag). Tue–Thu, 8–10am.

## Assets to attach every time
- Live dashboard: https://ashail33.github.io/clustbench/
- Repo: https://github.com/Ashail33/clustbench
- A screenshot of the interactive chart beats any static plot.

## Numbers of record (canonical release on master, Oct 2026: 61 algos × 140 tasks from 20 families × 5 seeds, 8,539 runs; see paper/clustbench and docs/data)
- Top mean ARI: learned_router v3/v5/v7 0.815, v4 0.814, v8 0.808, v1 0.788
- Best single algorithm: lmm_mcg_dual 0.769, lmm 0.765
- Classical: spectral 0.763, gmm 0.699, agglomerative 0.685, kmeans 0.655,
  birch 0.618, meanshift 0.417, optics 0.196, dbscan 0.094
- Synthesized: aura_v3 0.737, rapid 0.702, rapid_v3 0.699
- rl_pipeline: rank 46/61, mean ARI 0.604
- Unseen configs (docs/data_unseen, 7 configs, 35 tasks): micro-cluster
  graph methods 0.890 to 0.925, spectral 0.860, lmm 0.858, v3/v5/v7
  0.845, v1 0.808; no significant differences among leaders (CD 17.6)
- Leave-one-family-out: v3/v5/v7 0.815 to 0.745, v8 0.808 to 0.748,
  v1 0.788 to 0.728, v4 0.814 to 0.784; tied with lmm and spectral
- Superseded (r13, May 2026, 3 seeds): v7 0.877 and the "v7 0.879 to
  0.753 on unseen" result. Do not quote; see paper's Corrections section.

## Before publishing
- If PR #12 (k-means scaling fix, metric-direction guards) merges and the
  dashboard data is regenerated, re-check the k-means-family numbers.
- Name: Gagolewski's clustering-benchmarks package also imports as
  `clustbench`; Part 1 now says so.
