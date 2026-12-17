"""Turn the walk-forward predictions into a trading strategy and measure it.

The paper's rule (Algorithm 1): at the start of every month, rank all stocks by
the model's score, buy the top slice with equal weight, hold for one month, repeat.

Usage (from the Quantformer folder):
    python backtest.py --universe TAIEX                 # all seeds of that market, averaged
    python backtest.py --universe TAIEX --cost-bps 30   # different trading cost
    python backtest.py --universe all

Everything reads the oos.parquet files that run.py saved. Nothing is retrained.
Each row of oos is one stock in one month t:
    date      month t (the model has seen data up to the end of t)
    score     the model's view at the end of t
    next_ret  what the stock actually returned in month t+1
So "buy at the end of t, sell at the end of t+1" earns exactly next_ret.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MONTHS_PER_YEAR = 12


def holdings(oos, signal="score", frac=0.2, side="top"):
    """Return the rows we hold: the top (or bottom) `frac` of stocks by `signal`, per month.

    rank(pct=True) turns the scores of one month into percentiles between 0 and 1,
    so "top 20%" works the same whether a month has 300 or 1,000 stocks.
    """
    pct = oos.groupby("date")[signal].rank(pct=True)
    keep = pct > 1 - frac if side == "top" else pct <= frac
    return oos.loc[keep, ["date", "ric", "next_ret"]]


def monthly_returns(held):
    """Equal weight = plain average of the held stocks' next_ret, one number per month."""
    return held.groupby("date")["next_ret"].mean()


def strategy_returns(oos, signal="score", frac=0.2):
    """The portfolios we compare, as columns of one table (rows = months)."""
    top = monthly_returns(holdings(oos, signal, frac, "top"))
    bottom = monthly_returns(holdings(oos, signal, frac, "bottom"))
    market = oos.groupby("date")["next_ret"].mean()      # benchmark: every stock, equal weight
    return pd.DataFrame({
        "top": top,                 # the paper's rule: long only
        "market": market,           # what you'd get without any model
        "top - market": top - market,   # what the model adds over just holding everything
        "long-short": top - bottom,     # buy the top fifth, sell the bottom fifth
    })


def turnover(held):
    """Share of the portfolio that is replaced each month (0 = nothing changes, 1 = everything).

    With equal weights, each stock is 1/n of the portfolio. The stocks that are
    new this month (not held last month) are what we have to buy.
    """
    by_month = held.groupby("date")["ric"].apply(set).sort_index()
    out = {}
    prev = None
    for date, now in by_month.items():
        out[date] = 1.0 if prev is None else len(now - prev) / len(now)
        prev = now
    return pd.Series(out)


def after_costs(gross, turn, cost_bps):
    """Each replaced stock is sold and a new one bought: 2 trades x cost per trade."""
    return gross - turn * 2 * cost_bps / 10_000


def performance(r):
    """Standard numbers for a monthly return series."""
    wealth = (1 + r).cumprod()                            # value of 1 unit invested
    years = len(r) / MONTHS_PER_YEAR
    drawdown = wealth / wealth.cummax() - 1               # distance below the previous peak
    return pd.Series({
        "annual return": wealth.iloc[-1] ** (1 / years) - 1,
        "volatility": r.std() * np.sqrt(MONTHS_PER_YEAR),
        "Sharpe": r.mean() / r.std() * np.sqrt(MONTHS_PER_YEAR),   # no risk-free rate
        "max drawdown": drawdown.min(),
        "hit rate": (r > 0).mean(),                       # share of months with a gain
    })


def backtest(oos, signal="score", frac=0.2, cost_bps=20):
    table = strategy_returns(oos, signal, frac)
    turn = turnover(holdings(oos, signal, frac, "top")).reindex(table.index)
    table["top after costs"] = after_costs(table["top"], turn, cost_bps)
    stats = table.apply(performance).T
    return table, stats, turn


def latest_runs(results_dir, universe):
    """One oos.parquet per seed for one market: the full walk-forward, newest first.

    Quick test runs (e.g. --years 2024) cover fewer months, so we prefer the run
    with the most months, and among equals the newest.
    """
    runs = {}
    for f in sorted((results_dir / universe).glob("*_seed*_*/oos.parquet")):
        seed = f.parent.name.split("_")[1]
        months = pd.read_parquet(f, columns=["date"])["date"].nunique()
        if seed not in runs or months >= runs[seed][1]:
            runs[seed] = (f, months)                       # sorted by time, so newer wins ties
    return {seed: f for seed, (f, _) in runs.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--universe", nargs="+", required=True, help="market name(s) or 'all'")
    p.add_argument("--signal", default="score", help="score, logreg, mom, rev or turn")
    p.add_argument("--frac", type=float, default=0.2, help="slice held, 0.2 = top fifth")
    p.add_argument("--cost-bps", type=float, default=20, help="cost per trade in basis points")
    p.add_argument("--results-dir", type=Path, default=HERE / "results")
    args = p.parse_args()

    universes = (sorted(d.name for d in args.results_dir.iterdir() if d.is_dir() and d.name != "logs")
                 if args.universe == ["all"] else args.universe)
    pd.set_option("display.width", 200)

    summary = {}
    for u in universes:
        runs = latest_runs(args.results_dir, u)
        if not runs:
            print(f"{u}: no saved runs, run run.py first")
            continue
        per_seed = []
        for seed, path in runs.items():
            table, stats, turn = backtest(pd.read_parquet(path), args.signal, args.frac, args.cost_bps)
            per_seed.append(stats)
            table.to_csv(path.parent / f"backtest_{args.signal}.csv")
        stats = sum(per_seed) / len(per_seed)              # mean over seeds
        print(f"\n== {u}  ({len(runs)} seeds, signal {args.signal}, top {args.frac:.0%}, "
              f"{args.cost_bps:g} bps per trade, turnover of the last seed {turn.iloc[1:].mean():.0%}/month)")
        print(stats.round(3).to_string())
        summary[u] = stats.loc["top after costs"]

    if len(summary) > 1:
        print("\n== Top portfolio after costs, all markets")
        print(pd.DataFrame(summary).T.round(3).to_string())


if __name__ == "__main__":
    main()
