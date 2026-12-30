# Order flow prediction with LSTM and CNN-LSTM

This folder contains experiments on AAPL quote data from LSEG. Both models
use the last five bid and ask order-flow updates to estimate the mid-price
return at the next quote.

The inputs come from one book level: `BID`, `ASK`, `BIDSIZE` and `ASKSIZE`.
Changes in these quotes give two features, `bOF` and `aOF`, so each input
window has shape `(5, 2)`.

The mid-price is `(BID + ASK) / 2`. The target is its fractional change at
the next quote, multiplied by 10,000 to get basis points. One basis point
is 0.01%. The elapsed time between a prediction and its target varies
with the arrival of quotes.

## Code

[Order_Flow_Level1_Clean.ipynb](Order_Flow_Level1_Clean.ipynb) contains the
data preparation and exploratory experiments.
[finalise_order_flow.py](finalise_order_flow.py) runs a fresh comparison
and saves the models and results.

The two networks are:

- LSTM(16), followed by Dense(1).
- Conv1D with 8 filters and kernel size 2, followed by LSTM(16) and Dense(1).

They are compared with predicting zero, predicting the training mean and
linear regression on the flattened windows. Training uses Adam and MSE,
with a maximum of 20 epochs, batch size 16 and seed 42. The finalisation
script uses early stopping with patience 3 and restores the best validation
epoch.

The split is chronological. Scaling is fitted on training inputs only,
and windows crossing split boundaries are excluded. The current validity
check requires positive prices and sizes, with `ASK >= BID`. Invalid quotes
leave gaps; only complete flow windows with an available target are kept.

## Running it

Keep the notebook and script in the same folder and use that folder as the
notebook's working directory. Install the packages in the environment
selected as your notebook kernel:

```bash
python -m pip install numpy pandas matplotlib tensorflow lseg-data ipykernel
```

Downloading data requires authorised LSEG access. For a Desktop Session,
Workspace needs to be running on the same computer. The notebook reuses
its local CSV cache on later runs.

For the 30-minute sample below, set these values in the configuration cell:

```python
INSTRUMENT = "AAPL.O"
START = "2026-12-03T15:00:00Z"
END = "2026-12-03T15:30:00Z"
HISTORY_LENGTH = 5
```

Run notebook Sections 1–6, through splitting and scaling. Then run this in
the same kernel:

```python
%run -i finalise_order_flow.py
```

The script uses the prepared arrays, retrains both networks and selects
a predictor by validation MSE before evaluating the later test split.
It also reports training errors for comparison.

Each run is saved under `artifacts/` in a timestamped folder. This includes
the `.keras` models, CSV scores and predictions, learning curves and
`PROJECT_SUMMARY.md`. The saved `preprocessing_and_linear.npz` contains
the training scaler, linear coefficients and training mean. Apply the saved
scaler when reusing a network; its output is already in basis points.

## Results so far

The first 30-minute sample covered 3 December 2026, from 15:00 to 15:30 UTC.
It contained 96,421 raw events and 29,525 quote rows, leaving 3,144 usable
input windows after preparation.

These validation scores were recorded before the early-stopping
finalisation run:

| Predictor | MSE (bps²) | MAE (bps) |
| --- | ---: | ---: |
| Predict zero | 0.046213 | 0.136731 |
| Training mean | 0.046428 | 0.140935 |
| Linear regression | 0.046626 | 0.142695 |
| LSTM | 0.048704 | 0.152702 |
| CNN-LSTM | 0.050267 | 0.154778 |

Predicting zero had the lowest error on both measures. The neural networks
did not improve on that baseline in this experiment. Scores from later runs
should be reported with their data period and run configuration.

## Work still to do

The next step is to collect full trading sessions and evaluate on later
days, keeping flow calculations and windows within each session. The feed
meaning of zero quote values and the quoted-size units also need checking.

Trading costs, execution and profitability have not been evaluated. A
customer-facing prediction interface is planned after broader model testing.

Keep raw LSEG data and credentials out of Git, including notebook outputs
that contain them. Data use and redistribution are subject to the relevant
agreements; see the [LSEG usage guidance](https://developers.lseg.com/en/api-catalog/lseg-data-platform/lseg-data-library-for-python/documentation).

##IMPORTANT

This version uses Level 1 quotes because the dataset I could access contained only the reported bid and ask prices and their sizes. I did not have access to historical data for deeper order-book levels. The models therefore use bid and ask order flow calculated from this single level.

