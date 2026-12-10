"""Quantformer: everything needed to train and evaluate, with no Refinitiv code.

The notebook keeps the download and cleaning steps (R1, R2). This file starts
from a finished panel.parquet, so scripts can import it and run without
Workspace open:

    from quantformer import *
"""
import copy

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import LogisticRegression
from torch import nn

RECIPE = {
    "version": "v1",
    # data
    "window": 20, "features": ["ret_z", "log_turnover_z"], "q": 5,
    # model
    "d": 64, "heads": 16, "layers": 6, "ff_dim": 256, "dropout": 0.1,
    "pool": "cls",                        # + final LayerNorm, pre-norm encoder
    # training
    "lr": 1e-3, "batch": 64, "epochs": 50, "patience": 5,   # early stop on val loss
    "seed": 0,
    # evaluation
    "wf_years": (2016, 2024),             # train <= Y-2, val Y-1, predict Y
}

SIGNALS = ["score", "logreg", "mom", "rev", "turn"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loss_fn = nn.CrossEntropyLoss()


# ---------- sequences and labels ----------

def make_sequences(panel, window=RECIPE["window"]):
    seqs, metas = [], []
    for ric, g in panel.sort_values(["ric", "date"]).groupby("ric"):
        if len(g) < window:
            continue
        arr = g[RECIPE["features"]].to_numpy(dtype=float, na_value=np.nan)
        win = sliding_window_view(arr, window, axis=0).transpose(0, 2, 1)  # (n-19, 20, 2)
        end = g.iloc[window - 1:]                                          # row of month t
        ok = (end["in_index"].fillna(False).to_numpy(dtype=bool)
              & ~np.isnan(win).any(axis=(1, 2))
              & end["next_ret"].notna().to_numpy())
        seqs.append(win[ok])
        metas.append(end.loc[ok, ["ric", "date", "next_ret"]])
    X = np.concatenate(seqs).astype(np.float32)
    meta = pd.concat(metas, ignore_index=True)
    return X, meta


def add_labels(meta, q=RECIPE["q"]):
    meta = meta.copy()
    meta["label"] = meta.groupby("date")["next_ret"].transform(
        lambda s: pd.qcut(s.rank(method="first"), q, labels=False)
    )
    meta["label_month"] = meta["date"] + pd.offsets.MonthEnd(1)   # the month the answer comes from
    return meta


def to_tensors(X, meta):
    return (torch.tensor(X, dtype=torch.float32),
            torch.tensor(meta["label"].to_numpy(), dtype=torch.long))


# ---------- scoring and baselines ----------

def rank_ic(meta, score, per_month=False):
    meta = meta.copy()
    meta["score"] = score
    ic = meta.groupby("date")[["score", "next_ret"]].apply(
        lambda s: s["score"].corr(s["next_ret"], method="spearman")
    )
    return ic if per_month else ic.mean()


def ic_tstat(meta, score):
    ic = rank_ic(meta, score, per_month=True)
    return ic.mean() / (ic.std() / np.sqrt(len(ic)))


def flat(X):
    return X.reshape(len(X), -1)          # (N, 20, 2) -> (N, 40)


def momentum(X, skip_last=True):
    window = X[:, -13:-1, 0] if skip_last else X[:, -12:, 0]
    return window.sum(axis=1)


def reversal(X):
    return -X[:, -1, 0]


def fit_logreg(X, labels):
    return LogisticRegression(max_iter=1000).fit(flat(X), labels)


def logreg_score(model, X):
    return model.predict_proba(flat(X)) @ model.classes_


# ---------- model ----------

class Quantformer(nn.Module):
    def __init__(self, d=64, window=20, heads=16, layers=6, ff_dim=256, dropout=0.1, q=5, pool="cls"):
        super().__init__()
        self.input_proj = nn.Linear(2, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, window + 1, d))
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, norm=nn.LayerNorm(d),
                                             enable_nested_tensor=False)
        self.pool = pool
        self.head = nn.Linear(d, q)

    def forward(self, x):                           # (batch, 20, 2)
        x = self.input_proj(x)                      # (batch, 20, d)
        cls = self.cls.expand(x.size(0), -1, -1)    # (batch, 1, d)
        x = torch.cat([cls, x], dim=1)              # (batch, 21, d)
        x = x + self.pos                            # (batch, 21, d)
        x = self.encoder(x)                         # (batch, 21, d)
        x = x[:, 0] if self.pool == "cls" else x[:, 1:].mean(dim=1)  # (batch, d)
        return self.head(x)                         # (batch, q) logits


def make_model(recipe=RECIPE, dropout=None):
    r = recipe
    return Quantformer(d=r["d"], window=r["window"], heads=r["heads"], layers=r["layers"],
                       ff_dim=r["ff_dim"], dropout=r["dropout"] if dropout is None else dropout,
                       q=r["q"], pool=r["pool"]).to(device)


# ---------- training ----------

def predict_logits(model, X_t):
    model.eval()
    with torch.no_grad():
        logits = model(X_t.to(device))
    model.train()
    return logits


def score_from_logits(logits):
    probs = torch.softmax(logits, dim=1)
    classes = torch.arange(probs.shape[1], dtype=torch.float32, device=probs.device)
    return (probs @ classes).cpu().numpy()


def transformer_score(model, X_t):
    return score_from_logits(predict_logits(model, X_t))


def evaluate(model, X_t, y_t, meta):
    logits = predict_logits(model, X_t)
    return loss_fn(logits, y_t.to(device)).item(), rank_ic(meta, score_from_logits(logits))


def train(model, X_tr, y_tr, val_data, epochs=50, lr=1e-3, batch=64,
          patience=5, verbose=True):
    X_tr = torch.as_tensor(np.array(X_tr), dtype=torch.float32, device=device)
    y_tr = torch.as_tensor(np.array(y_tr), dtype=torch.long, device=device)
    X_va_t, y_va_t, m_va = val_data
    X_va_t, y_va_t = X_va_t.to(device), y_va_t.to(device)    # move once, not every epoch

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val, best_state, bad_epochs = float("inf"), None, 0
    n = len(X_tr)

    for epoch in range(epochs):
        model.train()
        total = torch.zeros((), device=device)
        perm = torch.randperm(n, device=device)          # shuffle on the GPU
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, yb = X_tr[idx], y_tr[idx]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)            # no .item() here
        train_loss = (total / n).item()                  # one sync per epoch

        val_loss, val_ic = evaluate(model, X_va_t, y_va_t, m_va)
        if verbose:
            print(f"epoch {epoch:2d}  train {train_loss:.4f}  val {val_loss:.4f}  IC {val_ic:+.4f}",
                  flush=True)

        if val_loss < best_val:
            best_val, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    return model


# ---------- walk-forward ----------

def walk_forward(X, meta, years, recipe=RECIPE, seed=None):
    seed = recipe["seed"] if seed is None else seed
    lm = meta["label_month"]
    oos = []
    for y in years:
        # 1. Masks for this fold (one clock: label_month)
        tr = (lm <= f"{y-2}-12-31").to_numpy()
        va = ((lm > f"{y-2}-12-31") & (lm <= f"{y-1}-12-31")).to_numpy()
        te = ((lm > f"{y-1}-12-31") & (lm <= f"{y}-12-31")).to_numpy()

        # 2. Transformer: fresh model, fixed recipe
        X_va_t, y_va_t = to_tensors(X[va], meta[va])
        torch.manual_seed(seed)
        model = train(make_model(recipe), X[tr], meta[tr]["label"].to_numpy(),
                      (X_va_t, y_va_t, meta[va]),
                      lr=recipe["lr"], batch=recipe["batch"],
                      epochs=recipe["epochs"], patience=recipe["patience"],
                      verbose=False)

        # 3. Logistic regression: refit on the SAME training rows
        logreg = fit_logreg(X[tr], meta[tr]["label"])

        # 4. Score every signal on the same out-of-sample rows
        X_te = X[te]
        m = meta[te].copy()
        m["score"] = transformer_score(model, torch.tensor(X_te, dtype=torch.float32))
        m["logreg"] = logreg_score(logreg, X_te)
        m["mom"] = momentum(X_te)
        m["rev"] = reversal(X_te)
        m["turn"] = -X_te[:, -1, 1]          # low turnover last month = high score
        oos.append(m)
        print(y, "train", tr.sum(), "transformer IC", round(rank_ic(m, m["score"]), 4), flush=True)

    return pd.concat(oos, ignore_index=True)


def summary(df, cols=SIGNALS):
    return pd.DataFrame({
        "rank IC": {c: rank_ic(df, df[c]) for c in cols},
        "t-stat":  {c: ic_tstat(df, df[c]) for c in cols},
    }).round(4)


def per_year(df, cols=SIGNALS):
    return df.groupby(df["label_month"].dt.year).apply(
        lambda d: pd.Series({c: rank_ic(d, d[c]) for c in cols})).round(4)
