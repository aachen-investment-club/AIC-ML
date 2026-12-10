"""Collect every saved run into one table.

    python compare.py                 # mean over seeds, one row per market and version
    python compare.py --runs          # every single run, one row each

Writes results/all_runs.csv and results/by_market.csv as well.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def load_runs(results_dir):
    rows = []
    for info_path in sorted(results_dir.glob("*/*/run.json")):
        info = json.loads(info_path.read_text())
        res = pd.read_csv(info_path.parent / "summary.csv", index_col=0)
        row = {
            "universe": info["universe"],
            "version": info["recipe"]["version"],
            "seed": info["seed"],
            "years": f'{info["years"][0]}-{info["years"][1]}',
            "months": info["months"],
            "minutes": info["minutes"],
            "finished": info["finished"],
            "folder": info_path.parent.name,
        }
        for sig in res.index:
            row[f"IC {sig}"] = res.loc[sig, "rank IC"]
            row[f"t {sig}"] = res.loc[sig, "t-stat"]
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", action="store_true", help="show every run instead of seed means")
    p.add_argument("--results-dir", type=Path, default=HERE / "results")
    args = p.parse_args()

    runs = load_runs(args.results_dir)
    if runs.empty:
        print("no runs yet in", args.results_dir)
        return
    runs.to_csv(args.results_dir / "all_runs.csv", index=False)

    ic_cols = [c for c in runs.columns if c.startswith("IC ")]
    by_market = runs.groupby(["universe", "version", "years"]).agg(
        seeds=("seed", "nunique"), months=("months", "max"),
        **{c: (c, "mean") for c in ic_cols},
        **{"sd IC score": ("IC score", "std")},
    ).round(4)
    by_market.to_csv(args.results_dir / "by_market.csv")

    pd.set_option("display.width", 200)
    if args.runs:
        print(runs.drop(columns=["folder"]).round(4).to_string(index=False))
    else:
        print("Mean rank IC over seeds (sd IC score = spread of the transformer across seeds)\n")
        print(by_market.to_string())


if __name__ == "__main__":
    main()
