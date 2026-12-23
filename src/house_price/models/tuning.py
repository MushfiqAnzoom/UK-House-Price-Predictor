"""Hyperparameter tuning for the XGBoost model on the validation period.

Each combination is trained on the training period with early stopping on the validation
period (which also chooses the number of trees). The combination with the lowest
validation MAPE wins. The test period is never used here.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import pandas as pd

from house_price.evaluation import regression_metrics
from house_price.models.xgboost_model import EARLY_STOPPING_ROUNDS, MAX_ROUNDS, XGBPriceModel

# A wider exploration (depth 2-5, min_child_weight 10-100) showed a flat plateau of
# 23.8-24.1% validation MAPE, so this grid brackets the best region rather than chasing it.
PARAM_GRID: dict[str, list[Any]] = {
    "max_depth": [3, 4, 6],
    "learning_rate": [0.05, 0.1],
    "min_child_weight": [1, 10, 30],
}


@dataclass(frozen=True)
class TuningResult:
    best_params: dict[str, Any]
    best_num_boost_round: int
    results: pd.DataFrame  # one row per combination, best first


def param_combinations(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Expand a grid into a list of parameter dicts, in a stable order."""
    keys = list(grid)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*grid.values())]


def tune_xgboost(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    grid: dict[str, list[Any]] = PARAM_GRID,
    device: str = "cpu",
    max_rounds: int = MAX_ROUNDS,
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
) -> TuningResult:
    """Try every combination in ``grid`` and return the one with the lowest validation MAPE."""
    rows: list[dict[str, Any]] = []
    for params in param_combinations(grid):
        model = XGBPriceModel(params, num_boost_round=max_rounds, device=device)
        model.fit(train, eval_df=valid, early_stopping_rounds=early_stopping_rounds)
        assert model.n_rounds_ is not None
        metrics = regression_metrics(valid["price"], model.predict(valid))
        rows.append({**params, "num_boost_round": model.n_rounds_, **metrics})

    best = min(rows, key=lambda row: row["mape"])
    results = pd.DataFrame(rows).sort_values("mape", kind="stable").reset_index(drop=True)
    return TuningResult(
        best_params={key: best[key] for key in grid},
        best_num_boost_round=int(best["num_boost_round"]),
        results=results,
    )
