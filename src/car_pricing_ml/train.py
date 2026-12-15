"""
Training and evaluation pipeline for car-pricing-ml.
Builds a leak-free scikit-learn preprocessing + Gradient Boosting pipeline,
tunes hyperparameters via 5-fold cross-validation, evaluates on a hold-out
test set, and serializes the trained model to disk.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    StandardScaler,
)

from car_pricing_ml.config import (
    CONDITION_ORDER,
    DATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    NOMINAL_COLS,
    NUMERIC_COLS,
    ORDINAL_COLS,
    PAINT_ORDER,
    PRICE_RANGE_MARGIN,
    TARGET,
)

RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    """Construct the end-to-end preprocessing and regression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            # Numeric pipeline:
            # - PolynomialFeatures(degree=2) creates squared terms (e.g., year^2) and
            #   interaction terms (e.g., year * mileage_km) to model non-linear depreciation.
            # - StandardScaler normalizes features to zero mean and unit variance.
            (
                "num",
                Pipeline(
                    [
                        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_COLS,
            ),
            # Ordinal pipeline:
            # Converts ordered text categories into integers (0, 1, 2, ...) preserving rank.
            # handle_unknown="use_encoded_value" safely maps unseen labels to -1.
            (
                "ord",
                OrdinalEncoder(
                    categories=[CONDITION_ORDER, PAINT_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ORDINAL_COLS,
            ),
            # Nominal pipeline:
            # One-hot encodes unordered categories into binary columns.
            # handle_unknown="ignore" prevents crashes if a new city or model appears at inference.
            (
                "nom",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                NOMINAL_COLS,
            ),
        ],
        remainder="drop",  # Ignore any unexpected columns not listed in config.py
    )

    # TransformedTargetRegressor automatically applies log(1 + y) before fitting
    # and exp(y) - 1 when predicting. This stabilizes variance across budget sedans
    # (~300k EGP) and luxury SUVs (~3.5M EGP) so expensive cars do not dominate errors.
    regressor = TransformedTargetRegressor(
        regressor=GradientBoostingRegressor(random_state=RANDOM_STATE),
        func=np.log1p,
        inverse_func=np.expm1,
    )

    # Combine preprocessing and model into a single serializable object
    return Pipeline(
        [
            ("prep", preprocessor),
            ("model", regressor),
        ]
    )


def evaluate(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute the regression metrics reported after training."""
    relative_error = np.abs(np.asarray(y_pred) - np.asarray(y_true)) / np.asarray(y_true)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae_egp": float(mean_absolute_error(y_true, y_pred)),
        "rmse_egp": float(root_mean_squared_error(y_true, y_pred)),
        "mape_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        # How often the true price falls inside the negotiation band, and within 10%
        "within_band_pct": float(np.mean(relative_error <= PRICE_RANGE_MARGIN) * 100),
        "within_10pct_pct": float(np.mean(relative_error <= 0.10) * 100),
    }


def run_training(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path | None = METRICS_PATH,
) -> dict[str, float]:
    """Load data, tune model hyperparameters, evaluate performance, and save artifact."""
    # Load dataset
    df = pd.read_csv(data_path)
    features = [col for col in df.columns if col != TARGET]
    X, y = df[features], df[TARGET]

    # Split 80% training / 20% hold-out test set.
    # Stratifying by "brand" ensures rare luxury makes (Mercedes, BMW) are balanced in both splits.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=df["brand"]
    )

    # Define hyperparameter search space for Gradient Boosting.
    param_distributions = {
        "model__regressor__n_estimators": [300, 450, 600, 800],
        "model__regressor__learning_rate": [0.03, 0.05, 0.07, 0.10],
        "model__regressor__max_depth": [3, 4, 5],
        "model__regressor__subsample": [0.8, 0.9, 1.0],
        "model__regressor__min_samples_leaf": [3, 5, 10],
    }

    # Run 5-fold cross-validated randomized search optimizing Mean Absolute Error (MAE)
    search = RandomizedSearchCV(
        estimator=build_pipeline(),
        param_distributions=param_distributions,
        n_iter=20,
        cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring="neg_mean_absolute_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,  # Use all available CPU cores
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    # Evaluate final model on the unseen 20% hold-out test set
    metrics = evaluate(y_test, best_model.predict(X_test))
    print("=== Hold-Out Test Set Performance ===")
    print(f"R² Score : {metrics['r2']:.4f}")
    print(f"MAE      : {metrics['mae_egp']:,.0f} EGP")
    print(f"RMSE     : {metrics['rmse_egp']:,.0f} EGP")
    print(f"MAPE     : {metrics['mape_pct']:.2f}%")
    print(f"In band  : {metrics['within_band_pct']:.1f}%")
    print(f"Within 10%: {metrics['within_10pct_pct']:.1f}%")

    # Ensure models/ folder exists and save the complete pipeline
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)
    print(f"\nSaved trained pipeline to: {model_path}")

    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **metrics,
            "best_params": search.best_params_,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        }
        metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved metrics to: {metrics_path}")

    return metrics


if __name__ == "__main__":
    run_training()
