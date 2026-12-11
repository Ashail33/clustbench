---
title: "My Best Model Overfit. Then I Checked the Test."
subtitle: "I drafted a post about my sophisticated model losing to a simple one on unseen data. Then I found the bug in my out-of-distribution test. The corrected result is less dramatic and more useful."
series: "Benchmarking 61 Clustering Algorithms, Part 5"
tags: [machine-learning, overfitting, generalization, meta-learning, data-science]
---

# My Best Model Overfit. Then I Checked the Test.

This post was supposed to be the one where my fanciest model falls off
a cliff. I'd already drafted it. Then I found the bug in my test, and
the real story turned out to be better.

By Part 4 I had learned routers sitting at the top of my clustering
leaderboard, beating the best single algorithm by about 0.05 ARI. But
a router is a memory. It wins by recognising that your dataset looks
like something it has seen before. The question that matters is what
happens when it doesn't.

## The first answer: a perfect cautionary tale

I built a config, `benchmark.unseen.yaml`, designed to look like
nothing in the training grid: new sample sizes, dimensionalities and k
values, a 10× outlier extremity the training set never used, and seeds
far outside the training range.

The first run told a story almost too clean to be true:

| algorithm | trained ARI | unseen ARI | Δ |
|---|---|---|---|
| `learned_router_v7` (rank 1) | 0.879 | 0.753 | −0.126 |
| `learned_router` (v1, the simplest) | 0.817 | 0.840 | +0.023 |
| `lmm` (a Laplacian mixture model) | 0.78 | 0.845 | +0.065 |

The most sophisticated router lost 13 points. The simplest one gained.
A plain mixture model won outright. I wrote it up as "my best model
overfit, a simpler one won", with the bias-variance trade-off as the
moral. It was going to be the most shareable post in the series.

## What was wrong with the test

When I later added validity controls to the whole benchmark, two
problems surfaced:

- **The unseen config had a YAML bug.** It set `reg_covar: 1e-4`, which
  YAML 1.1 reads as a *string*, not a number. GMM failed on every
  task, so it never produced a single out-of-distribution result, and
  missing results silently drop out of an algorithm's average.
- **The routers were trained on an older, narrower grid:** three seeds
  instead of five, with one dataset family (inverse PCA) missing.

Fixed and retrained, the same unseen test says something different:

| algorithm | trained ARI | unseen ARI |
|---|---|---|
| micro-cluster graph methods (4) | 0.74 to 0.77 | **0.890 to 0.925** |
| `spectral` | 0.763 | 0.860 |
| `lmm` | 0.765 | 0.858 |
| `learned_router_v3 / v5 / v7` | 0.815 | 0.845 |
| `learned_router` (v1) | 0.788 | 0.808 |

The top routers didn't collapse. They *rose*. And none of the
differences among the leaders is statistically significant: with only
35 unseen tasks, the critical difference is 17.6 ranks. These
configurations also turned out to be easier on average than the
training families, so this split mostly tests whether a dispatch rule
transfers to new settings of familiar data. It does.

## The harder test: hide a whole family

New settings of familiar data aren't the scary case. The scary case is
a *kind* of data the router has never seen. So the stricter test
retrains each router with one entire dataset family held out, then
scores it on that family. On the same 140 tasks:

| router | normal | family held out | drop |
|---|---|---|---|
| v3, v5, v7 | 0.815 | 0.745 | −0.070 |
| v8 | 0.808 | 0.748 | −0.060 |
| v1 (simplest) | 0.788 | 0.728 | −0.060 |
| v4 (most robust) | 0.814 | 0.784 | −0.030 |

Now the routers do lose ground, and the losses are concentrated where
the family's winner is unusual. Hold out the moons family and v3 can no
longer learn to send moons to `louvain_knn`; it loses 0.70 ARI there.
Hold out the karate graph and it costs 0.32.

Against LMM and spectral clustering on the same tasks, no held-out
router differs significantly (mean differences between −0.037 and
+0.020). Off-distribution, a router is statistically tied with the best
single algorithm. Not worse. Not better.

And the simple-beats-sophisticated moral? Gone. The simplest router,
v1, loses as much as the fancy ones. The most robust is v4, one of the
more elaborate.

## Three things I now believe

1. **A router's edge comes from having seen the family's winner.** In
   distribution that edge is real and significant. On a genuinely new
   kind of data it vanishes, and a well-chosen single algorithm (LMM or
   spectral) does just as well with far less machinery.

2. **"Unseen" is two different questions.** New settings of a familiar
   kind of data, and a kind of data you've never seen. They give
   opposite-looking answers, so pick the one that matches how you'll
   deploy.

3. **Check the test that produced your favourite result.** My broken
   test produced the cleanest, most quotable finding in the whole
   project. That should have been the warning sign. The more a result
   flatters your narrative, the harder you should look at the harness
   that produced it.

## The practical upshot

If your data resembles a family the router has seen, use the router:
it's measurably better. If you're facing a genuinely new kind of data,
start with LMM or spectral clustering, which tie the router there and
are much easier to explain. Either way, the in-distribution leaderboard
overstates what you'll get on new families, by about 0.03 to 0.07 ARI
here, and the only way to know the number for your setting is to build
the held-out test on purpose.

You can reproduce all of it; the unseen config and the
leave-one-family-out evaluation ship in the repo:
https://github.com/Ashail33/clustbench

---

*Part 4: "Training a Model to Pick the Right Clustering Algorithm."
Next, Part 6: "Teaching a Reinforcement-Learning Agent to Cluster
From Primitives."*
