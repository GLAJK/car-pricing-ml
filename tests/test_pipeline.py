"""
Automated pytest suite for car-pricing-ml.
Verifies dataset schema, model serialization, prediction output structure,
unseen-category resilience, and Egyptian market domain rules.
"""

import joblib
import numpy as np
import pandas as pd
import pytest

from car_pricing_ml.config import (
    CONDITION_ORDER,
    DATA_PATH,
    FEATURE_COLS,
    NOMINAL_COLS,
    NUMERIC_COLS,
    ORDINAL_COLS,
    PAINT_ORDER,
    TARGET,
)
from car_pricing_ml.predict import CarPricePredictor
from car_pricing_ml.train import build_pipeline, evaluate


# scope="module" loads the CSV once for the entire test file instead of per test
@pytest.fixture(scope="module")
def sample_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


# Trains a lightweight model on 400 rows inside pytest's temporary directory (tmp_path_factory)
# so unit tests run in ~1 second without overwriting your production models/ file.
@pytest.fixture(scope="module")
def trained_predictor(tmp_path_factory, sample_dataset) -> CarPricePredictor:
    subset = sample_dataset.head(400)
    X = subset.drop(columns=[TARGET])
    y = subset[TARGET]

    pipe = build_pipeline()
    pipe.fit(X, y)

    temp_model_path = tmp_path_factory.mktemp("models") / "test_model.joblib"
    joblib.dump(pipe, temp_model_path)

    return CarPricePredictor(model_path=temp_model_path)


# Reusable reference vehicle dictionary used across multiple domain tests
@pytest.fixture
def baseline_car() -> dict:
    return {
        "brand": "Nissan",
        "model": "Sunny",
        "body_type": "Sedan",
        "year": 2023,
        "mileage_km": 40000,
        "transmission": "Automatic",
        "fuel_type": "Benzine",
        "engine_cc": 1500,
        "condition": "Used - Excellent",
        "paint_condition": "Fabrika (Original Paint)",
        "city": "Cairo",
        "payment_method": "Cash",
    }


def test_dataset_schema_and_integrity(sample_dataset: pd.DataFrame) -> None:
    """Verify CSV contains all expected columns, zero nulls, and valid category values."""
    expected_cols = set(NUMERIC_COLS + ORDINAL_COLS + NOMINAL_COLS + [TARGET])
    assert expected_cols.issubset(set(sample_dataset.columns))
    assert sample_dataset.isnull().sum().sum() == 0
    assert (sample_dataset[TARGET] > 0).all()
    assert set(sample_dataset["condition"].unique()).issubset(set(CONDITION_ORDER))
    assert set(sample_dataset["paint_condition"].unique()).issubset(set(PAINT_ORDER))


def test_prediction_output_structure(
    trained_predictor: CarPricePredictor, baseline_car: dict
) -> None:
    """Verify predict() returns properly rounded EGP integers and valid range bounds."""
    result = trained_predictor.predict(baseline_car)

    assert set(result.keys()) == {
        "estimated_price_egp",
        "fair_range_low_egp",
        "fair_range_high_egp",
    }
    assert (
        result["fair_range_low_egp"] < result["estimated_price_egp"] < result["fair_range_high_egp"]
    )
    assert result["estimated_price_egp"] % 1000 == 0


def test_fabrika_paint_premium(trained_predictor: CarPricePredictor, baseline_car: dict) -> None:
    """Domain rule: Original Fabrika paint must appraise higher than a repainted exterior."""
    fabrika_price = trained_predictor.predict(baseline_car)["estimated_price_egp"]

    repainted_car = {**baseline_car, "paint_condition": "Repainted Exterior"}
    repainted_price = trained_predictor.predict(repainted_car)["estimated_price_egp"]

    assert fabrika_price > repainted_price


def test_depreciation_by_age_and_mileage(
    trained_predictor: CarPricePredictor, baseline_car: dict
) -> None:
    """Domain rule: Newer, low-mileage car must appraise higher than older, high-mileage car."""
    newer_price = trained_predictor.predict(baseline_car)["estimated_price_egp"]

    older_car = {**baseline_car, "year": 2015, "mileage_km": 165000}
    older_price = trained_predictor.predict(older_car)["estimated_price_egp"]

    assert newer_price > older_price


def test_handles_unseen_categories_gracefully(
    trained_predictor: CarPricePredictor, baseline_car: dict
) -> None:
    """Ensure unknown brand/city inputs do not raise encoding errors at inference."""
    unseen_car = {**baseline_car, "brand": "UnseenBrand", "city": "NewAdministrativeCapital"}
    result = trained_predictor.predict(unseen_car)
    assert result["estimated_price_egp"] > 0


def test_missing_model_file_raises_error(tmp_path) -> None:
    """Ensure CarPricePredictor raises a clear FileNotFoundError if not yet trained."""
    with pytest.raises(FileNotFoundError):
        CarPricePredictor(model_path=tmp_path / "nonexistent_model.joblib")


def test_missing_features_raise_clear_error(
    trained_predictor: CarPricePredictor, baseline_car: dict
) -> None:
    """A car dict with absent keys must fail with the names of the missing features."""
    incomplete = {k: v for k, v in baseline_car.items() if k not in {"year", "city"}}
    with pytest.raises(ValueError, match="year, city"):
        trained_predictor.predict(incomplete)


def test_feature_cols_match_dataset(sample_dataset: pd.DataFrame) -> None:
    """FEATURE_COLS must be exactly the dataset's columns minus the target."""
    assert set(FEATURE_COLS) == set(sample_dataset.columns) - {TARGET}
    assert len(FEATURE_COLS) == len(set(FEATURE_COLS))


def test_evaluate_reports_perfect_and_imperfect_predictions() -> None:
    """evaluate() should return zero error for a perfect fit and a positive MAPE otherwise."""
    y_true = pd.Series([100_000.0, 200_000.0, 400_000.0])

    perfect = evaluate(y_true, y_true.to_numpy())
    assert perfect["r2"] == pytest.approx(1.0)
    assert perfect["mae_egp"] == pytest.approx(0.0)

    off_by_ten_percent = evaluate(y_true, y_true.to_numpy() * 1.1)
    assert off_by_ten_percent["mape_pct"] == pytest.approx(10.0)


def test_evaluate_reports_how_often_prices_land_in_the_band() -> None:
    """Half the predictions are 2% off (inside the band), half are 20% off (outside)."""
    y_true = pd.Series([100_000.0] * 4)
    y_pred = np.array([102_000.0, 98_000.0, 120_000.0, 80_000.0])

    metrics = evaluate(y_true, y_pred)

    assert metrics["within_band_pct"] == pytest.approx(50.0)
    assert metrics["within_10pct_pct"] == pytest.approx(50.0)
