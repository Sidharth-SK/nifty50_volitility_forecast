"""Daily OHLCV behind an interface, cached to Parquet."""
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]


class DataProvider(ABC):
    @abstractmethod
    def fetch(self, symbol: str, start: str) -> pd.DataFrame:
        """Daily bars from `start`: COLUMNS, sorted tz-naive DatetimeIndex."""


class YFinanceProvider(DataProvider):
    def fetch(self, symbol, start):
        import yfinance as yf  # type: ignore # imported here so tests don't need it

        raw = yf.Ticker(symbol).history(start=start, auto_adjust=True)
        if raw.empty:
            raise RuntimeError(f"No data returned for {symbol}")

        df = raw.rename(columns=str.lower)[COLUMNS]
        df.index = df.index.tz_localize(None).normalize()
        df.index.name = "date"

        # Before 16:00 IST, today's bar is still forming: drop it.
        now = pd.Timestamp.now(tz="Asia/Kolkata")
        if now.hour < 16:
            df = df[df.index < now.tz_localize(None).normalize()]

        df = df.dropna(subset=["open", "high", "low", "close"])
        return df[~df.index.duplicated(keep="last")].sort_index()


class CachedProvider(DataProvider):
    """Wraps any provider. Hits the source only if there is no cache file."""

    def __init__(self, source: DataProvider, cache_dir="cache"):
        self.source = source
        self.cache_dir = Path(cache_dir)

    def fetch(self, symbol, start, refresh=False):
        path = self.cache_dir / f"{symbol.strip('^')}_{start}.parquet"
        if path.exists() and not refresh:
            return pd.read_parquet(path)
        df = self.source.fetch(symbol, start)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
        return df


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1)) # pyright: ignore[reportReturnType]


if __name__ == "__main__":
    df = CachedProvider(YFinanceProvider()).fetch("^NSEI", "2010-01-01")
    r = log_returns(df["close"]).dropna()
    years = (df.index[-1] - df.index[0]).days / 365.25
    print(f"{len(df)} rows, {df.index[0].date()} to {df.index[-1].date()} ({years:.1f} years)")
    print(f"rows with high < low: {(df.high < df.low).sum()}")
    print(f"rows with zero volume: {(df.volume == 0).sum()}")
    print("5 largest absolute log returns:")
    print(r.loc[r.abs().sort_values(ascending=False).index[:5]])