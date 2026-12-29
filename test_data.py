import numpy as np # type: ignore
import pandas as pd

from data import COLUMNS, CachedProvider, DataProvider, log_returns


class FakeProvider(DataProvider):
    calls = 0

    def fetch(self, symbol, start):
        self.calls += 1
        idx = pd.date_range(start, periods=3, freq="B", name="date")
        return pd.DataFrame(1.0, index=idx, columns=COLUMNS)


def test_second_load_comes_from_cache(tmp_path):
    fake = FakeProvider()
    cached = CachedProvider(fake, tmp_path)
    first = cached.fetch("^NSEI", "2020-01-01")
    second = cached.fetch("^NSEI", "2020-01-01")
    assert fake.calls == 1
    pd.testing.assert_frame_equal(first, second, check_freq=False)


def test_log_returns_add_up():
    close = pd.Series([20000.0, 20200.0, 19998.0])
    assert np.isclose(log_returns(close).sum(), np.log(19998 / 20000))
