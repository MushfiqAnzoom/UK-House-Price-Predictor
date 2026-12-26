"""XGBoost price model.

- Trained on log(price): errors on the log scale behave like percentage errors, which
  matches the headline MAPE metric and tames the long tail of expensive homes.
- Categorical features use XGBoost's native categorical support. The category list is
  learned from the training data only; categories never seen in training (for example a
  new postcode sector) become missing values, which XGBoost handles.
- Runs on CPU by default. ``device="cuda"`` uses an NVIDIA GPU if available.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import xgboost as xgb

from house_price.features import CATEGORICAL_FEATURES, build_features

DEVICES = ("cpu", "cuda")
SAVE_FORMAT_VERSION = 1
BOOSTER_FILE = "booster.ubj"
META_FILE = "model_meta.json"
MAX_ROUNDS = 5000
EARLY_STOPPING_ROUNDS = 100

DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "seed": 42,
}


class XGBPriceModel:
    """Gradient-boosted trees predicting sale price from the features in ``features.py``."""

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        num_boost_round: int = MAX_ROUNDS,
        device: str = "cpu",
    ) -> None:
        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
        self.params: dict[str, Any] = {**DEFAULT_PARAMS, **(params or {})}
        self.num_boost_round = num_boost_round
        self.device = device
        self.categories_: dict[str, list[str]] | None = None
        self.booster_: xgb.Booster | None = None
        self.n_rounds_: int | None = None

    def _matrix(self, df: pd.DataFrame, with_label: bool) -> xgb.DMatrix:
        assert self.categories_ is not None
        features = build_features(df)
        for col in CATEGORICAL_FEATURES:
            # Fixed category list from training. Unseen values are set to missing first,
            # explicitly (pandas is deprecating silent conversion of unknown categories).
            known = self.categories_[col]
            values = features[col].where(features[col].isin(known))
            features[col] = pd.Categorical(values, categories=known)
        label = np.log(df["price"].to_numpy(dtype=float)) if with_label else None
        return xgb.DMatrix(features, label=label, enable_categorical=True)

    def fit(
        self,
        df: pd.DataFrame,
        eval_df: pd.DataFrame | None = None,
        early_stopping_rounds: int | None = None,
    ) -> Self:
        """Train on ``df``. With ``eval_df`` and ``early_stopping_rounds``, stop adding trees
        once the validation error has not improved for that many rounds."""
        if df.empty:
            raise ValueError("cannot fit on an empty DataFrame")
        if early_stopping_rounds is not None and eval_df is None:
            raise ValueError("early stopping needs eval_df")

        features = build_features(df)
        self.categories_ = {
            col: sorted(features[col].dropna().unique().tolist()) for col in CATEGORICAL_FEATURES
        }
        dtrain = self._matrix(df, with_label=True)
        evals = [(self._matrix(eval_df, with_label=True), "valid")] if eval_df is not None else []

        self.booster_ = xgb.train(
            {**self.params, "device": self.device},
            dtrain,
            num_boost_round=self.num_boost_round,
            evals=evals,
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=False,
        )
        if early_stopping_rounds is not None:
            self.n_rounds_ = self.booster_.best_iteration + 1
        else:
            self.n_rounds_ = self.num_boost_round
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict sale prices in GBP."""
        if self.booster_ is None or self.n_rounds_ is None:
            raise RuntimeError("model is not fitted; call fit() first")
        log_pred = self.booster_.predict(
            self._matrix(df, with_label=False), iteration_range=(0, self.n_rounds_)
        )
        return np.exp(log_pred)

    def save(self, directory: Path) -> None:
        """Save the trees (XGBoost's own format) and the metadata needed to rebuild the
        exact training-time preprocessing (category lists, number of trees) as JSON.

        Pickle is avoided on purpose: it breaks across library versions and can run
        arbitrary code when loaded.
        """
        if self.booster_ is None or self.categories_ is None or self.n_rounds_ is None:
            raise RuntimeError("model is not fitted; call fit() first")
        directory.mkdir(parents=True, exist_ok=True)
        self.booster_.save_model(str(directory / BOOSTER_FILE))
        meta = {
            "format_version": SAVE_FORMAT_VERSION,
            "params": self.params,
            "num_boost_round": self.num_boost_round,
            "n_rounds": self.n_rounds_,
            "categories": self.categories_,
            "xgboost_version": xgb.__version__,
        }
        (directory / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, device: str = "cpu") -> Self:
        """Load a model written by :meth:`save`."""
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        if meta.get("format_version") != SAVE_FORMAT_VERSION:
            raise ValueError(f"unsupported model format version {meta.get('format_version')}")
        model = cls(meta["params"], num_boost_round=meta["num_boost_round"], device=device)
        booster = xgb.Booster()
        booster.load_model(str(directory / BOOSTER_FILE))
        booster.set_param({"device": device})
        model.booster_ = booster
        model.categories_ = meta["categories"]
        model.n_rounds_ = meta["n_rounds"]
        return model

    def feature_importance(self) -> pd.Series:
        """Total gain contributed by each feature, as a share of all gain (sums to 1)."""
        if self.booster_ is None:
            raise RuntimeError("model is not fitted; call fit() first")
        gain = pd.Series(self.booster_.get_score(importance_type="total_gain"), dtype=float)
        return (gain / gain.sum()).sort_values(ascending=False)
