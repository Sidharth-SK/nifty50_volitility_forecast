import numpy as np #type: ignore
import pytest #type: ignore

from evaluate import HORIZON, qlike, rmse, walk_forward


def test_no_future_data_reaches_training():
    for train, test in walk_forward(4165):
        # the last training target ends on day train.max() + HORIZON
        assert train.max() + HORIZON < test.min()


def test_every_later_row_is_tested_once():
    tested = np.concatenate([test for _, test in walk_forward(4165)])
    assert np.array_equal(tested, np.arange(1000 + HORIZON, 4165))


def test_rmse():
    assert rmse([0.02, -0.01, 0.10], [0, 0, 0]) == pytest.approx(0.05916, abs=1e-5)


def test_qlike():
    assert qlike([0.2], [0.2]) == pytest.approx(0)
    assert qlike([0.2], [0.1]) == pytest.approx(1.6137, abs=1e-4)
    assert qlike([0.2], [0.3]) == pytest.approx(0.2554, abs=1e-4)