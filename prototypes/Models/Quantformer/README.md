# Quantformer replication

A replication of **Quantformer** (Zhang et al., 2024, [arXiv 2404.00424](https://arxiv.org/abs/2404.00424)), extended to six stock markets and tested with a walk-forward backtest.

The model sees each stock's last 20 months of return and turnover. It predicts which fifth of next month's returns the stock lands in (5 classes). Each month we rank stocks by the model's score and buy the top 20%, equal-weighted.

**Hypothesis:** the signal is stronger in retail-heavy markets (China, Taiwan, Vietnam) than in institutional ones (US, UK, Japan).

## Results so far (walk-forward 2016–2024, 108 months, mean of 3 seeds)

| Market | Type | Rank IC | Top 20% after costs (yearly) | Sharpe | Long-short (yearly) |
|---|---|---|---|---|---|
| VNINDEX | retail | 0.078 | 19.0% | 1.29 | +10.6% |
| TAIEX | retail | 0.080 | 9.9% | 0.93 | −4.1% |
| CSI800 | retail | 0.066 | −2.1% | 0.00 | +5.0% |
| FTSE350 | control | 0.011 | 3.0% | 0.27 | −0.1% |
| SP1500 | control | 0.009 | 6.3% | 0.41 | −3.4% |
| TOPIX500 | control | −0.009 | 3.8% | 0.32 | −3.2% |

- The IC supports the hypothesis: it is clearly positive in retail markets (t-stat 3.7–5.2) and noise in the controls.
- Only Vietnam clearly turns the IC into money.
- In Taiwan the model ranks the *typical* stock correctly (median returns rise from quintile 1 to 5), but a few huge "mania" winners sit in its worst quintile, so the *mean* goes the wrong way.
- 2025–2026 is kept locked as a final test and has not been used.

## Folder layout

```
quantformer.ipynb   download from Refinitiv (R1) and build the panel (R2)
quantformer.py      everything else: sequences, labels, model, training, walk-forward, IC
run.py              train + walk-forward on one or more markets, saves results
compare.py          table of IC per market (mean over seeds)
backtest.py         turn oos predictions into a monthly portfolio, with costs
data/               processed_<MARKET>_2010/panel.parquet (not in git)
results/            one folder per run (not in git)
```

`data/` and `results/` should be in `.gitignore`.

## Setup

Python 3.10+ with `torch`, `pandas`, `numpy`, `scikit-learn`, `pyarrow`. Downloading data also needs `lseg-data` and a Refinitiv Workspace open.

## Workflow

**1. Get data** (slow, serial; done in Jupyter)
Set `UNIVERSE` in `quantformer.ipynb`, then run R1 (download) and R2 (clean and build the panel). The output is `data/processed_<UNIVERSE>_2010/panel.parquet`.
Check member-list access first: `ld.get_data([ric], ["TR.IndexConstituentRIC"])` must return members. Finding an index in Workspace search is not enough.

**2. Train and predict**
```
python run.py --list                                      # markets that have a panel
python run.py --universe CSI800 --seeds 0 1 2             # one market, 3 seeds
python run.py --universe all --seeds 0 1 2 --parallel 3   # all markets, 3 at a time
python run.py --universe TAIEX --years 2016               # quick test on one year
```
Each run is saved in `results/<MARKET>/v1_seed<k>_<timestamp>/`:
- `oos.parquet`: one row per stock-month with the score and baseline signals.
- `summary.csv`, `per_year.csv`: IC tables.
- `run.json`: recipe, seed, years, runtime, git commit.

Logs of parallel runs go to `results/logs/`.

**3. Compare IC**
```
python compare.py          # mean over seeds per market  -> results/by_market.csv
python compare.py --runs   # every single run            -> results/all_runs.csv
```

**4. Backtest**
```
python backtest.py --universe all                         # model score, top 20%, 20 bps
python backtest.py --universe VNINDEX --signal mom        # a baseline instead
python backtest.py --universe all --frac 0.1 --cost-bps 40
```
For each seed, `backtest.py` uses the run with the most months, so quick test runs are skipped. It prints annual return, volatility, Sharpe, max drawdown and hit rate for: top, market, top − market, long-short, and top after costs.

## Method

- **Inputs:** 20 months × 2 features (monthly return, log turnover), each z-scored across stocks per month.
- **Labels:** next month's return, split into 5 quantiles per month.
- **Model (recipe v1, locked):** linear embedding to d = 64, learned positional embedding, CLS token, 6 pre-norm encoder layers (16 heads, FFN 256, dropout 0.1), final LayerNorm, linear to 5 classes. 301,957 weights.
- **Training:** cross-entropy, Adam lr 1e-3, batch 64, up to 50 epochs, early stopping on validation loss (patience 5).
- **Score:** the expected class, Σ p(k)·k.
- **Walk-forward:** to predict year Y, train on years ≤ Y−2 and validate on Y−1. Repeat for Y = 2016…2024 and stack the predicted years into `oos.parquet`.
- **Baselines:** logistic regression on the same inputs, momentum (12-1), short-term reversal, low turnover.
- **IC:** Spearman correlation of score and next-month return per month, then averaged. The t-stat is mean / (std / √months).

## Known limitations

- The backtest trades at the same month-end close the score uses. In reality you trade a bit later.
- Suspended stocks and stocks at their price limit are treated as tradeable.
- Costs are a flat 20 bps per trade, which is likely too low for Vietnam and small Taiwanese stocks.
- There is no risk-free rate in the Sharpe ratio.
- Some returns look like data errors (for example 6467.TW, Jan 2019, +1830%). Capital reductions are probably not adjusted.
- Many rows have exactly zero return (suspended or illiquid stocks), which may inflate the IC.
- Recipe choices were made after seeing CSI800 results. That is why 2025–26 stays locked.

## Next steps

- `checks.py`: IC on the more-traded half and the zero-return share, on Taiwan and Vietnam.
- Retrain monthly instead of yearly.
- Final test on 2025–2026, run once.
