"""Reproduce the historical comparison figures and leave-family-out experiment."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from clustbench import stats
from clustbench.recommend import CANDIDATES, predict, reference
from clustbench.training_data import training_path, excluded_datasets

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
OUT = ROOT / "docs" / "reports" / "historical"
TEAL, NAVY, RUST = "#087e79", "#193450", "#b4411e"


def save(fig, name, note):
    fig.text(.04, .025, note, color=NAVY, fontsize=9)
    fig.savefig(OUT / (name + ".svg"), bbox_inches="tight", metadata={"Date": None})
    path = OUT / (name + ".svg")
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def figures(df):
    scores = stats.configuration_matrix(stats.task_matrix(df, "ari"))
    times = stats.task_matrix(df, "wall_time_s")
    paired = stats.task_matrix(df, "ari").index.intersection(times.index)
    ari = stats.configuration_matrix(stats.task_matrix(df, "ari").loc[paired]).mean()
    seconds = stats.configuration_matrix(times.loc[paired]).median()
    frontier = []
    for a in seconds.sort_values().index:
        if not frontier or ari[a] > ari[frontier[-1]]:
            frontier.append(a)
    fig, (ax, table) = plt.subplots(1, 2, figsize=(12, 5.7), gridspec_kw={"width_ratios": [1.6, 1]})
    fig.subplots_adjust(bottom=.22, wspace=.12, left=.08, right=.97)
    ax.set_xscale("log")
    ax.scatter(seconds, ari, color=NAVY, alpha=.55, s=22)
    ax.plot(seconds[frontier], ari[frontier], "o-", color=TEAL)
    table.axis("off")
    table.set_title("Frontier in speed order", loc="left")
    for x, label, align in ((.01, "Algorithm", "left"), (.74, "ms", "right"), (.98, "ARI", "right")):
        table.text(x, .95, label, ha=align, color=NAVY, weight="bold")
    for i, a in enumerate(frontier):
        y = .88 - i * .85 / len(frontier)
        table.text(.01, y, a, color=TEAL, fontsize=9)
        table.text(.74, y, f"{1000 * seconds[a]:.2f}", ha="right", fontsize=9)
        table.text(.98, y, f"{ari[a]:.3f}", ha="right", fontsize=9)
    ax.set(xlabel="Median runtime across configurations (seconds, log scale)", ylabel="Mean ARI")
    ax.set_title("Quality and runtime on shared tasks", loc="left")
    save(fig, "frontier", "Historical runs • The line connects algorithms with no faster, equally accurate alternative. Router scores predate family holdout.")
    ranks = stats.average_ranks(scores)
    cd = stats.nemenyi_cd(len(ranks), len(scores))
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.subplots_adjust(bottom=.19, left=.24)
    top = ranks.head(15).sort_values(ascending=False)
    ax.barh(top.index, top, color=NAVY, height=.15)
    ax.scatter(top, top.index, color=TEAL, s=45)
    ax.axvline(top.min() + cd, color=RUST, linestyle="--", label=f"Best rank + CD ({cd:.2f})")
    ax.legend(loc="upper right")
    ax.set_title("Top 15 by mean ARI rank", loc="left")
    ax.set_xlabel("Average rank across configurations (lower is better)")
    save(fig, "ranks", f"Historical runs • Nemenyi critical difference at 5% across {len(ranks)} algorithms and {len(scores)} configurations. Ties share a rank.")
    means = scores.groupby(level="dataset_id").mean()
    matrix = means[ranks.head(12).index].loc[means.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(11, 9))
    fig.subplots_adjust(bottom=.28, left=.24)
    image = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=min(0, matrix.min().min()), vmax=1)
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(matrix)), matrix.index)
    ax.set_title("Where leading algorithms struggle", loc="left")
    fig.colorbar(image, ax=ax, label="Mean ARI")
    save(fig, "families", "Historical runs • Top 12 by ARI rank. Rows run from lowest to highest mean ARI across all algorithms.")


def experiment():
    obs = reference()
    rows = []
    for key, features, scores in obs:
        result = predict(features, obs, exclude=key[0])
        assert key[0] not in result["neighbors"]
        first = result["ranking"][0]
        actual = scores[CANDIDATES.index(first["algo"])]
        rows.append(dict(zip(stats.TASK_KEYS, key), choice=first["algo"], predicted=first["predicted_ari"],
                         spread=first["family_sd"], ari=actual, oracle=max(scores),
                         lmm=scores[CANDIDATES.index("lmm")], absolute_error=abs(actual-first["predicted_ari"])))
    predictions = pd.DataFrame(rows)
    predictions.to_csv(OUT / "predictions.csv", index=False, float_format="%.8g")
    means = predictions.groupby("dataset_id")[["ari", "lmm", "oracle", "absolute_error"]].mean()
    means.to_csv(OUT / "families.csv", float_format="%.8g")
    print(means.mean())


def trajectory_audit():
    rows = []
    for t in json.loads((DATA / "trajectories.json").read_text()):
        if t["algo"] not in {"kmeans", "kmeans_trimmed", "parallel_kmeans", "rl_pipeline"}:
            continue
        costs = np.asarray([s["cost"] for s in t["steps"]], float)
        if len(costs) < 2 or not np.isfinite(costs).all():
            continue
        rows.append(dict(algo=t["algo"], steps=len(costs), rising_steps=int((np.diff(costs) > 1e-6).sum()),
                         terminal_above_min=bool(costs[-1] > costs.min() + 1e-6)))
    table = pd.DataFrame(rows).groupby("algo").agg(
        trajectories=("steps", "size"), median_steps=("steps", "median"),
        increases=("rising_steps", "sum"), ended_above_min=("terminal_above_min", "sum"))
    table.to_csv(OUT / "trajectories.csv")
    print(table)


if __name__ == "__main__":
    if training_path().resolve() != (DATA / "results.json").resolve() or excluded_datasets():
        raise SystemExit("Use the bundled training data without exclusions for this audit.")
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlepad": 16,
                         "axes.titlecolor": NAVY, "svg.hashsalt": "clustbench", "svg.fonttype": "none"})
    figures(pd.DataFrame(json.loads(training_path().read_text())))
    experiment()
    trajectory_audit()
