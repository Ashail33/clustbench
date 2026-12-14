"""Audit the October archives and the two papers' shared numerical results."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from clustbench.stats import summarize

PAPER = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((PAPER.parent / "docs" / path).read_text())


def scores(folder):
    df = pd.DataFrame(read(f"{folder}/results.json"))
    means = df.groupby("algo").ari.mean()
    return df, means, means.round(12).rank(method="min", ascending=False)


def main():
    core, score, rank = scores("data")
    unseen, other, position = scores("data_unseen")
    lofo = read("data/router_lofo.json")["summary"]
    assert (len(core), len(score), core.dataset_id.nunique()) == (8539, 61, 20)
    assert (len(unseen), len(other), unseen.dataset_id.nunique()) == (2170, 62, 7)
    assert set(other.index) - set(score.index) == {"chameleon"}
    stats = summarize(core, "ari")
    saved = read("data/summary.json")["ari"]
    saved.update(saved.pop("posthoc"))
    assert stats["average_ranks"] == saved["average_ranks"]
    for algo, ci in stats["bootstrap_ci"].items():
        for key in ("mean", "ci_low", "ci_high"):
            assert np.isclose(ci[key], saved["bootstrap_ci"][algo][key])
    assert (stats["n_complete_tasks"], stats["n_configurations"]) == (139, 28)
    ranks = stats["average_ranks"]
    assert round(stats["friedman"]["statistic"], 2) == 679.46
    assert round(stats["nemenyi_cd"], 2) == 19.38
    assert stats["n_holm_comparisons"] == 1830
    assert sum(r["rank"] <= ranks[0]["rank"] + stats["nemenyi_cd"] for r in ranks) == 35
    pair = next(p for p in stats["pairwise_wilcoxon_holm"]
                if p["a"] == "learned_router_v3" and p["b"] == "lmm")
    assert round(pair["mean_diff"], 4) == 0.0502
    assert round(pair["median_diff"], 4) == 0.0008
    assert pair["n_nonzero"] == 22 and pair["p_holm"] == 1
    assert round(pair["p"], 4) == 0.0335
    ecg = core[core.dataset_id == "ts_ecg200"].groupby("algo").ari.mean()
    assert round(ecg["flh_cycle_product"], 3) == 0.356
    assert round(ecg["flhmm"], 3) == 0.214
    assert len(set(core.dataset_id) & set(unseen.dataset_id)) == 6
    times = core[core.wall_time_s > 0.01].wall_time_repeats
    cv = times.map(lambda x: np.std(x) / np.mean(x))
    assert len(cv) == 7431
    assert tuple((100 * cv.quantile([0.5, 0.9])).round(1)) == (5.4, 16.4)

    wall = core.groupby("algo").wall_time_s.median()
    source = (PAPER / "algorithms/algorithms.tex").read_text()
    table = source.split(r"\label{tab:final}")[1].split(r"\bottomrule")[0]
    rows = re.findall(r"\\code\{([^}]+)\}[^&\n]* & (.+?) \\\\", table)
    errors = []
    assert len(rows) == 37
    for name, row in rows:
        a = name.replace(r"\_", "_")
        held = f"{lofo[a]['lofo_mean_ari']:.3f}" if a in lofo else "--"
        expected = [f"{score[a]:.3f}", str(int(rank[a])), held,
                    f"{other[a]:.3f}", str(int(position[a])), f"{wall[a]:.3f}"]
        actual = re.sub(r"\\textbf\{([^}]+)\}", r"\1", row).split(" & ")
        if expected != actual:
            errors.append((a, actual, expected))
    assert not errors, errors

    for folder, completed, failed in (("data_bigdata", 530, 141), ("data_shapes", 11328, 12)):
        assert len(read(f"{folder}/results.json")) == completed
        assert len(read(f"{folder}/failures.json")) == failed
    graph = pd.DataFrame(read("data_fastgraph/results_all.json"))
    large = graph[graph.n_samples == 100000].groupby("algo")
    for a, ari, seconds in (("lmm", 0.837, 40.10), ("mcg_cf", 0.859, 0.74)):
        assert large.size()[a] == 22
        assert round(large.ari.mean()[a], 3) == ari
        assert round(large.wall_time_s.median()[a], 2) == seconds
    print(f"Verified {len(rows)} standings rows and archive checks.")


if __name__ == "__main__":
    main()
