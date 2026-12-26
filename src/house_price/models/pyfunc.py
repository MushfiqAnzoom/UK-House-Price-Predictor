"""MLflow "pyfunc" wrapper: packages the whole prediction path as one model.

The saved model is more than the XGBoost trees: it includes feature building, the
training-time category lists and the conversion from log-price back to GBP. Packaging
them together means serving code passes in raw sale fields and gets prices back, with no
chance of re-implementing preprocessing slightly differently (training/serving skew).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow.pyfunc
import numpy as np
import pandas as pd

from house_price.features import MODEL_INPUT_COLUMNS
from house_price.models.xgboost_model import XGBPriceModel

MODEL_DIR_ARTIFACT = "model_dir"


class PricePyfunc(mlflow.pyfunc.PythonModel):
    """Loads a saved :class:`XGBPriceModel` and predicts prices from raw sale fields."""

    def load_context(self, context: Any) -> None:
        self.model = XGBPriceModel.load(Path(context.artifacts[MODEL_DIR_ARTIFACT]))

    def predict(
        self, context: Any, model_input: pd.DataFrame, params: dict[str, Any] | None = None
    ) -> np.ndarray:
        missing = set(MODEL_INPUT_COLUMNS) - set(model_input.columns)
        if missing:
            raise ValueError(f"missing input columns: {sorted(missing)}")
        return self.model.predict(model_input[MODEL_INPUT_COLUMNS])
