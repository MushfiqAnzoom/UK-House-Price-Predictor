"""Regression metrics for price predictions."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _as_arrays(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if true.shape != pred.shape:
        raise ValueError(f"shape mismatch: y_true {true.shape} vs y_pred {pred.shape}")
    if true.size == 0:
        raise ValueError("cannot compute metrics on empty arrays")
    if np.isnan(true).any() or np.isnan(pred).any():
        raise ValueError("inputs contain NaN")
    return true, pred


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error, in the units of the target (GBP)."""
    true, pred = _as_arrays(y_true, y_pred)
    return float(np.mean(np.abs(true - pred)))


def _ape(y_true: ArrayLike, y_pred: ArrayLike) -> np.ndarray:
    true, pred = _as_arrays(y_true, y_pred)
    if (true <= 0).any():
        raise ValueError("percentage errors need strictly positive true values")
    return np.abs(true - pred) / true * 100


def mape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute percentage error, in percent (12.5 means 12.5%)."""
    return float(np.mean(_ape(y_true, y_pred)))


def median_ape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Median absolute percentage error, in percent. Robust to a few huge misses."""
    return float(np.median(_ape(y_true, y_pred)))


def regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """All headline metrics in one dict."""
    return {
        "mae": mae(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "median_ape": median_ape(y_true, y_pred),
        "n": float(np.asarray(y_true).size),
    }
