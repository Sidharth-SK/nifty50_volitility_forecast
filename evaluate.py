"""Walk-forward splits and scoring for the 5-day volatility forecaster."""
import numpy as np #type: ignore

HORIZON = 5  # the target on day t uses returns from t+1 to t+HORIZON


def walk_forward(n_rows, initial_train=1000, test_size=250, gap=HORIZON):
    """Yield (train_rows, test_rows). Rows must be sorted oldest first."""
    test_start = initial_train + gap
    while test_start < n_rows:
        test_end = min(test_start + test_size, n_rows)
        train_rows = np.arange(0, test_start - gap)
        test_rows = np.arange(test_start, test_end)
        yield train_rows, test_rows
        test_start = test_end


def rmse(actual, forecast):
    """Typical size of the miss. Lower is better."""
    actual, forecast = np.asarray(actual), np.asarray(forecast)
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def qlike(actual, forecast):
    """Takes volatilities, not variances. Punishes low forecasts harder."""
    actual, forecast = np.asarray(actual), np.asarray(forecast)
    x = actual**2 / forecast**2
    return float(np.mean(x - np.log(x) - 1))