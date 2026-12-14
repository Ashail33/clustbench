"""Rebuild a run directory's results tables from its per-run JSON artifacts.

Every (algorithm, task) run writes ``artifacts/metrics_<algo>__<task>.json``
holding the full Record. If ``results.parquet`` / ``results.csv`` /
``summary.json`` are missing or stale (e.g. an interrupted sweep, or the
Parquet writer failed), this regenerates them without re-running anything.

    python scripts/rebuild_results.py runs/my_run [runs/other_run ...]
"""
from __future__ import annotations

import argparse
import json
import pathlib

from clustbench.cli.run import results_frame, write_results, write_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=pathlib.Path)
    args = ap.parse_args()
    for run in args.runs:
        rows = [json.loads(p.read_text()) for p in sorted((run / "artifacts").glob("metrics_*.json"))]
        attempts = run / "attempts.json"
        if attempts.exists():
            expected = {a["run_id"] for a in json.loads(attempts.read_text()) if a["status"] == "success"}
            if any(row.get("run_id") for row in rows):
                rows = [r for r in rows if r.get("run_id") in expected]
                if {r["run_id"] for r in rows} != expected:
                    raise ValueError(f"{run}: some successful artifacts are missing")
        if not rows:
            raise ValueError(f"{run}: no matching records to rebuild")
        df = results_frame(rows)
        write_results(df, run)
        manifest = run / "manifest.json"
        config = json.loads(manifest.read_text()).get("config", {}) if manifest.exists() else {}
        roster = [a["name"] for a in config.get("algorithms", [])]
        write_summary(df, run, algos=roster or None)
        print(f"{run}: {len(df)} rows")


if __name__ == "__main__":
    main()
