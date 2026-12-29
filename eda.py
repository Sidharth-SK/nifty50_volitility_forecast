"""Volitility persistencey calculation"""
import sys

import matplotlib.pyplot as plt
import numpy as np #type: ignore
import pandas as pd

H = 5      # forecast horizon, trading days
YEAR = 252 # trading days per year


def load(path):
    df = pd.read_parquet(path)
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.set_index("date")
    return df.sort_index()


def add_columns(df):
    out = df.copy()
    out["ret"] = np.log(out["close"]).diff()

    # Trailing: uses days t-4 .. t (known at today's close)
    out["rv_past"] = np.sqrt(YEAR * out["ret"].pow(2).rolling(H).mean())
    # Target: uses days t+1 .. t+5 (NOT known at today's close)
    out["target"] = out["rv_past"].shift(-H)

    hl = np.log(out["high"] / out["low"])
    co = np.log(out["close"] / out["open"])
    gk_var = 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2
    out["gk_past"] = np.sqrt(YEAR * gk_var.rolling(H).mean())
    return out


def acf(series, max_lag):
    s = series.dropna()
    return [s.autocorr(lag) for lag in range(1, max_lag + 1)]


def report(df):
    r = df["ret"].dropna()
    band = 1.96 / np.sqrt(len(r))
    print(f"rows: {len(df)}   noise band: +/-{band:.3f}")
    print("\nlag   returns   squared returns")
    a, b = acf(r, 20), acf(r**2, 20)
    for lag in (1, 2, 5, 10, 20):
        print(f"{lag:>3}   {a[lag-1]:+.3f}    {b[lag-1]:+.3f}")

    both = df[["rv_past", "gk_past", "target"]].dropna()
    print("\ncorrelation with target (no shared days):")
    print(both.corr()["target"].drop("target").round(3).to_string())
    print("\naverage annualised vol:")
    print(both.mean().round(3).to_string())


def plot(df, path="eda.png"):
    fig, ax = plt.subplots(3, 1, figsize=(10, 12))

    df["rv_past"].plot(ax=ax[0], lw=0.8)
    ax[0].set_title("5-day realized volatility (annualised)")

    lags = np.arange(1, 41)
    r = df["ret"].dropna()
    ax[1].bar(lags - 0.2, acf(r, 40), width=0.4, label="returns")
    ax[1].bar(lags + 0.2, acf(r**2, 40), width=0.4, label="squared returns")
    band = 1.96 / np.sqrt(len(r))
    ax[1].axhline(band, ls="--", c="grey")
    ax[1].axhline(-band, ls="--", c="grey")
    ax[1].set_title("Autocorrelation by lag")
    ax[1].legend()

    ax[2].scatter(df["rv_past"], df["target"], s=4, alpha=0.3)
    ax[2].set(xscale="log", yscale="log", xlabel="past 5 days",
              ylabel="next 5 days", title="Past vs next volatility (log scale)")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"\nsaved {path}")


def main():
    df = add_columns(load(sys.argv[1]))
    report(df)
    plot(df)


if __name__ == "__main__":
    main()
