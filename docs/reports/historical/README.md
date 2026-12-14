# Historical benchmark audit

These figures describe the 8,539 observations in the repository at
`f133a56`. The ARI analysis matches 61 algorithms on 139 shared seeds
across 28 configurations. A single missing MeanShift result excludes
one seed. The paired comparisons average shared seeds within a
configuration. The live dashboard can contain a newer benchmark.

| Figure | Reading guide |
| --- | --- |
| [Quality and runtime](frontier.svg) | A point on the frontier has no faster, equally accurate alternative in these observations. Times come from the historical environment. |
| [Difficulty by family](families.svg) | Each cell averages configuration-level ARI for one algorithm in one family. |
| [Rank comparison](ranks.svg) | The line marks the best rank plus the Nemenyi critical difference at 5%. All displayed algorithms fall within that distance. This does not establish equivalence. |

The historical learned routers could encounter sibling seeds during
training. Use the newer nested evaluation for claims about unseen families.

## Recommendation experiment

For each of 140 tasks, exclude its entire family before scaling features
and selecting neighbors. The query uses a deterministic sample of up to
512 observations. Features describe sample size, dimension, requested k,
and pairwise and nearest-neighbor distances. Among the five nearest
distinct training families, one task per family contributes an ARI for
each of six candidates. The selection rule maximizes mean ARI minus
0.25 times the sample standard deviation. This is a risk preference.
The spread is not a calibrated confidence interval.

| Strategy | Mean ARI, equal weight per family |
| --- | ---: |
| Experimental recommendation | 0.684 |
| Always LMM | 0.724 |
| Best of six after seeing the labels | 0.774 |

The selected algorithm's predicted ARI had mean absolute error 0.257.
For this experiment LMM is the stronger default. These are replayed
outcomes using historical algorithm settings. The last row uses ground
truth and is unavailable for new data.

[Per-family metrics](families.csv) · [Task predictions](predictions.csv)

## Trajectories

Among 140 archived trajectories per method, 30 RL runs and 75 trimmed
k-means runs ended above the minimum recorded cost. Standard and parallel
k-means each had zero such runs. A lower intermediate cost does not
establish better ARI. The RL policy can change representations and trimmed
k-means can sacrifice full-data inertia to reduce sensitivity to outliers.
Keep intermediate labels and evaluate them separately before adopting a
stopping rule. [Trajectory counts](trajectories.csv)

## Reproduction

Run `python scripts/research_audit.py` from the repository root with the
bundled data and the pinned research environment. The feature extraction
step needs access to the original real datasets or cached copies. It
rejects synthetic replacements.
