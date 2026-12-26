"""Tests for the XGBoost model and its tuning. Small synthetic data so they run fast."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from house_price.evaluation import mape
from house_price.features import FEATURE_COLUMNS
from house_price.models.tuning import param_combinations, tune_xgboost
from house_price.models.xgboost_model import XGBPriceModel

FAST = {"learning_rate": 0.2, "max_depth": 4}

MakeSales = Callable[..., pd.DataFrame]


@pytest.fixture
def train(make_sales: MakeSales) -> pd.DataFrame:
    return make_sales(800, seed=1)


@pytest.fixture
def valid(make_sales: MakeSales) -> pd.DataFrame:
    return make_sales(300, seed=2, start="2024-01-01", end="2024-12-31")


def test_learns_price_structure(train: pd.DataFrame, valid: pd.DataFrame) -> None:
    model = XGBPriceModel(FAST, num_boost_round=200).fit(train)
    pred = model.predict(valid)

    assert pred.shape == (len(valid),)
    assert (pred > 0).all()
    naive = np.full(len(valid), train["price"].median())
    assert mape(valid["price"], pred) < 10
    assert mape(valid["price"], pred) < mape(valid["price"], naive) / 2


def test_early_stopping_chooses_number_of_trees(train: pd.DataFrame, valid: pd.DataFrame) -> None:
    model = XGBPriceModel(FAST, num_boost_round=2000)
    model.fit(train, eval_df=valid, early_stopping_rounds=20)

    assert model.n_rounds_ is not None
    assert 1 <= model.n_rounds_ < 2000


def test_early_stopping_without_eval_data_raises(train: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="needs eval_df"):
        XGBPriceModel(FAST).fit(train, early_stopping_rounds=10)


def test_categories_come_from_training_data_only(train: pd.DataFrame, valid: pd.DataFrame) -> None:
    unseen = valid.copy()
    unseen.loc[unseen.index[0], "postcode"] = "E20 9ZZ"  # sector not in training
    model = XGBPriceModel(FAST, num_boost_round=50).fit(train)

    assert "E20 9" not in model.categories_["postcode_sector"]
    pred = model.predict(unseen)
    assert np.isfinite(pred).all()  # unseen category is treated as missing, not a crash


def test_same_seed_gives_same_predictions(train: pd.DataFrame, valid: pd.DataFrame) -> None:
    a = XGBPriceModel(FAST, num_boost_round=50).fit(train).predict(valid)
    b = XGBPriceModel(FAST, num_boost_round=50).fit(train).predict(valid)
    np.testing.assert_array_equal(a, b)


def test_fit_does_not_modify_input(train: pd.DataFrame) -> None:
    before = train.copy()
    XGBPriceModel(FAST, num_boost_round=10).fit(train)
    pd.testing.assert_frame_equal(train, before)


def test_feature_importance_shares_sum_to_one(train: pd.DataFrame) -> None:
    importance = XGBPriceModel(FAST, num_boost_round=50).fit(train).feature_importance()

    assert importance.sum() == pytest.approx(1.0)
    assert set(importance.index) <= set(FEATURE_COLUMNS)
    assert importance.index[0] == "property_type"  # the strongest signal in the fake data


def test_predict_before_fit_raises(valid: pd.DataFrame) -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        XGBPriceModel().predict(valid)


def test_invalid_device_raises() -> None:
    with pytest.raises(ValueError, match="device must be one of"):
        XGBPriceModel(device="tpu")


def test_fit_on_empty_raises(train: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="empty"):
        XGBPriceModel().fit(train.iloc[0:0])


# ---- tuning ----------------------------------------------------------------------------


def test_param_combinations_expands_grid_in_order() -> None:
    combos = param_combinations({"a": [1, 2], "b": ["x", "y"]})
    assert combos == [
        {"a": 1, "b": "x"},
        {"a": 1, "b": "y"},
        {"a": 2, "b": "x"},
        {"a": 2, "b": "y"},
    ]


def test_tune_picks_lowest_validation_mape(train: pd.DataFrame, valid: pd.DataFrame) -> None:
    grid = {"max_depth": [2, 4], "learning_rate": [0.2]}
    result = tune_xgboost(train, valid, grid=grid, max_rounds=300, early_stopping_rounds=20)

    assert len(result.results) == 2
    assert result.results["mape"].is_monotonic_increasing  # best first
    best_row = result.results.iloc[0]
    assert result.best_params == {"max_depth": best_row["max_depth"], "learning_rate": 0.2}
    assert result.best_num_boost_round == best_row["num_boost_round"]
    assert type(result.best_params["max_depth"]) is int  # plain Python types, not numpy


# ---- save / load -----------------------------------------------------------------------


def test_save_and_load_give_identical_predictions(
    train: pd.DataFrame, valid: pd.DataFrame, tmp_path
) -> None:
    model = XGBPriceModel(FAST, num_boost_round=50).fit(train)
    model.save(tmp_path / "m")
    loaded = XGBPriceModel.load(tmp_path / "m")

    np.testing.assert_allclose(loaded.predict(valid), model.predict(valid), rtol=1e-6)
    assert loaded.categories_ == model.categories_
    assert loaded.n_rounds_ == model.n_rounds_


def test_save_unfitted_raises(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        XGBPriceModel().save(tmp_path / "m")


def test_load_rejects_unknown_format_version(train: pd.DataFrame, tmp_path) -> None:
    import json

    XGBPriceModel(FAST, num_boost_round=5).fit(train).save(tmp_path / "m")
    meta_path = tmp_path / "m" / "model_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["format_version"] = 999
    meta_path.write_text(json.dumps(meta))

    with pytest.raises(ValueError, match="unsupported model format"):
        XGBPriceModel.load(tmp_path / "m")
