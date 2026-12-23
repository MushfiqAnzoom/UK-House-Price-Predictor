"""Tests for regression metrics."""

import numpy as np
import pytest

from house_price.evaluation import mae, mape, median_ape, regression_metrics


def test_mae() -> None:
    assert mae([100, 200, 300], [110, 190, 300]) == pytest.approx(20 / 3)


def test_mape_is_in_percent() -> None:
    # errors: 10%, 5%, 0%
    assert mape([100, 200, 300], [110, 190, 300]) == pytest.approx(5.0)


def test_median_ape_ignores_one_huge_miss() -> None:
    true = [100, 100, 100, 100, 100]
    pred = [101, 102, 103, 104, 1000]
    assert median_ape(true, pred) == pytest.approx(3.0)
    assert mape(true, pred) > 100


def test_perfect_predictions_score_zero() -> None:
    y = np.array([250_000, 400_000])
    assert regression_metrics(y, y) == {"mae": 0.0, "mape": 0.0, "median_ape": 0.0, "n": 2.0}


@pytest.mark.parametrize(
    ("y_true", "y_pred", "message"),
    [
        ([1, 2], [1], "shape mismatch"),
        ([], [], "empty"),
        ([1, float("nan")], [1, 2], "NaN"),
    ],
)
def test_bad_inputs_raise(y_true: list, y_pred: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        mae(y_true, y_pred)


def test_percentage_errors_need_positive_truth() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        mape([0, 100], [10, 100])
