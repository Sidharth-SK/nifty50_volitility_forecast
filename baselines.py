import numpy as np #type: ignore
import pandas as pd #type: ignore
from evaluate import walk_forward, rmse, qlike
from eda import add_columns

def naive(target, horizon=5):
    out = np.full(len(target), np.nan)
    out[horizon:] = target[:-horizon]
    return out

def ewma(returns, lam=0.94):
    var = np.full(len(returns), np.nan)
    start = np.flatnonzero(~np.isnan(returns))[0]
    var[start] = returns[start] ** 2
    for t in range(start + 1, len(returns)):
        if np.isnan(returns[t]):
            var[t] = var[t - 1]
        else:
            var[t] = lam * var[t - 1] + (1 - lam) * returns[t] ** 2
    return np.sqrt(252 * var)

def score(target, forecast):
    test = np.concatenate([te for _, te in walk_forward(len(target))])
    return rmse(target[test], forecast[test]), qlike(target[test], forecast[test])

def load(path):
    """Return (close, target) as equal-length arrays, oldest first."""
    df = pd.read_parquet(path)
    df = add_columns(df)
    close = df["close"].to_numpy(dtype=float)
    target = df["target"].to_numpy(dtype=float)
    return close, target
    raise NotImplementedError  # copy the loading and target lines from eda.py

if __name__ == "__main__":
    close, target = load("cache/NSEI_2010-01-01.parquet")
    returns = np.r_[np.nan, np.diff(np.log(close))]
    forecasts = {"naive": naive(target), "ewma": ewma(returns)}

    keep = ~np.isnan(target)  # forecasts are built first, then rows dropped
    for name, f in forecasts.items():
        r, q = score(target[keep], f[keep])
        print(f"{name:6s} RMSE={r:.4f} QLIKE={q:.4f}")