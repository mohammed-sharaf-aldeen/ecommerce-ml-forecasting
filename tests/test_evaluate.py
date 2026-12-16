import pytest

from ecom_ml.evaluate import mae, regression_metrics, rmse, smape


def test_metrics_on_known_values():
    actual = [1, 2, 3]
    predicted = [2, 2, 1]

    assert mae(actual, predicted) == pytest.approx(1.0)
    assert rmse(actual, predicted) == pytest.approx((5 / 3) ** 0.5)
    assert smape([0, 2], [0, 4]) == pytest.approx(100 / 3)
    assert regression_metrics(actual, predicted) == {
        "mae": 1.0,
        "rmse": pytest.approx((5 / 3) ** 0.5),
        "smape": pytest.approx(500 / 9),
    }


def test_smape_handles_two_zero_values():
    assert smape([0, 0], [0, 0]) == 0
