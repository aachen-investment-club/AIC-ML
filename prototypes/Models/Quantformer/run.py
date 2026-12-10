"""Run the walk-forward on one or more markets and save every result.

Examples (from the Quantformer folder):
    python run.py --list                                  # which markets have a panel
    python run.py --universe CSI800                       # one market, seed 0
    python run.py --universe CSI800 --seeds 0 1 2         # three seeds
    python run.py --universe CSI800 SP1500 --parallel 2   # two markets at the same time
    python run.py --universe CSI800 --years 2024          # quick test: one fold only

Each run writes to results/<universe>/<version>_seed<k>_<timestamp>/:
    oos.parquet   every out-of-sample row with all signals
    summary.csv   rank IC and t-stat per signal
    per_year.csv  IC per label year
    run.json      recipe, seed, data, timing, so every number is traceable
In parallel mode each market also gets a log file in results/logs/.
Then `python compare.py` puts all runs in one table.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent


def panel_path(universe, start_year, data_dir):
    return data_dir / f"processed_{universe}_{start_year}" / "panel.parquet"


def available(start_year, data_dir):
    return sorted(p.parent.name[len("processed_"):-len(f"_{start_year}")]
                  for p in data_dir.glob(f"processed_*_{start_year}/panel.parquet"))


def run_one(universe, seeds, years, start_year, data_dir, results_dir, threads=None):
    import torch
    if threads:
        torch.set_num_threads(threads)      # parallel runs: share the CPU instead of fighting over it
    from quantformer import RECIPE, add_labels, device, make_sequences, per_year, summary, walk_forward
    import pandas as pd

    path = panel_path(universe, start_year, data_dir)
    print(f"== {universe}: loading {path}", flush=True)
    t0 = time.time()
    panel = pd.read_parquet(path)
    X, meta = make_sequences(panel)
    meta = add_labels(meta)
    print(f"{universe}: {len(X)} sequences, {meta['ric'].nunique()} stocks, "
          f"{time.time() - t0:.0f}s to build. Device: {device}", flush=True)

    for seed in seeds:
        t1 = time.time()
        print(f"\n== {universe} seed {seed}", flush=True)
        oos = walk_forward(X, meta, years, seed=seed)
        minutes = (time.time() - t1) / 60

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = results_dir / universe / f"{RECIPE['version']}_seed{seed}_{stamp}"
        out.mkdir(parents=True, exist_ok=True)

        res = summary(oos)
        oos.to_parquet(out / "oos.parquet", index=False)
        res.to_csv(out / "summary.csv")
        per_year(oos).to_csv(out / "per_year.csv")
        info = {
            "universe": universe,
            "seed": seed,
            "recipe": RECIPE,
            "years": [min(years), max(years)],
            "months": int(oos["date"].nunique()),
            "rows": len(oos),
            "zero_return_share": float((oos["next_ret"] == 0).mean()),
            "minutes": round(minutes, 1),
            "finished": stamp,
            "panel": str(path),
            "device": str(device),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "git_commit": git_commit(),
        }
        (out / "run.json").write_text(json.dumps(info, indent=2, default=str))
        print(res, flush=True)
        print(f"saved {out}  ({minutes:.1f} min)", flush=True)


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def run_parallel(args, universes):
    """Start one python process per market, at most --parallel at a time."""
    log_dir = args.results_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    waiting, running = list(universes), []
    while waiting or running:
        while waiting and len(running) < args.parallel:
            u = waiting.pop(0)
            log = open(log_dir / f"{u}_{datetime.now():%Y%m%d-%H%M%S}.log", "w")
            cmd = [sys.executable, "-u", str(HERE / "run.py"), "--universe", u,
                   "--seeds", *map(str, args.seeds), "--years", str(args.years[0]), str(args.years[-1]),
                   "--start-year", str(args.start_year),
                   "--threads", str(max(1, (os.cpu_count() or 2) // args.parallel)),
                   "--data-dir", str(args.data_dir), "--results-dir", str(args.results_dir)]
            running.append((u, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
            print(f"started {u}  (log: {log.name})", flush=True)
        time.sleep(5)
        for item in running[:]:
            u, proc, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                print(f"finished {u}: {'ok' if proc.returncode == 0 else 'FAILED, see log'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--universe", nargs="+", help="market name(s), e.g. CSI800 SP1500, or 'all'")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--years", nargs="+", type=int, default=None,
                   help="one year (2024) or a first and last year (2016 2024); default: recipe wf_years")
    p.add_argument("--parallel", type=int, default=1, help="how many markets at the same time")
    p.add_argument("--start-year", type=int, default=2010)
    p.add_argument("--data-dir", type=Path, default=HERE / "data")
    p.add_argument("--results-dir", type=Path, default=HERE / "results")
    p.add_argument("--list", action="store_true", help="show markets with a panel and stop")
    p.add_argument("--threads", type=int, default=None, help=argparse.SUPPRESS)  # set by --parallel
    args = p.parse_args()

    found = available(args.start_year, args.data_dir)
    if args.list or not args.universe:
        print("markets with a panel:", ", ".join(found) or "none")
        return

    universes = found if args.universe == ["all"] else args.universe
    missing = [u for u in universes if u not in found]
    if missing:
        sys.exit(f"no panel for {missing}. Build it in the notebook first (R1, R2). Found: {found}")

    if args.years is None:
        from quantformer import RECIPE
        args.years = list(RECIPE["wf_years"])
    first, last = args.years[0], args.years[-1]
    args.years = list(range(first, last + 1))

    if len(universes) > 1 and args.parallel > 1:
        run_parallel(args, universes)
    else:
        for u in universes:
            run_one(u, args.seeds, args.years, args.start_year, args.data_dir, args.results_dir,
                    args.threads)


if __name__ == "__main__":
    main()
