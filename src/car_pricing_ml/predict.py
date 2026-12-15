"""
Inference wrapper for car-pricing-ml.
Decouples model loading and prediction formatting from any frontend (Streamlit, FastAPI, CLI).
"""

from pathlib import Path

import joblib
import pandas as pd

from car_pricing_ml.config import (
    FEATURE_COLS,
    MODEL_PATH,
    PRICE_RANGE_MARGIN,
    PRICE_ROUNDING_EGP,
)


def _round_egp(value: float) -> int:
    """Round to the nearest 1,000 EGP, the way cars are priced in Egypt."""
    return int(round(value / PRICE_ROUNDING_EGP) * PRICE_ROUNDING_EGP)


class CarPricePredictor:
    """Loads a trained car pricing pipeline and generates EGP market valuations."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        # Fail fast with a clear message if the user forgot to train the model first
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at '{model_path}'. "
                "Run `uv run car-pricing-ml train` first."
            )
        # Load the entire scikit-learn pipeline (preprocessors + regressor) into memory
        self.model = joblib.load(model_path)

    def predict(self, car_specs: dict) -> dict[str, int]:
        """
        Predict market price and fair negotiation range for a single vehicle.

        Args:
            car_specs: Dictionary containing all 12 vehicle feature keys.

        Returns:
            Dictionary with the point estimate and a negotiation range of
            ±PRICE_RANGE_MARGIN, each rounded to 1,000 EGP.

        Raises:
            ValueError: If any of the 12 feature keys is missing.
        """
        missing = [col for col in FEATURE_COLS if col not in car_specs]
        if missing:
            raise ValueError(f"Missing vehicle features: {', '.join(missing)}")

        # Convert the single dictionary into a 1-row DataFrame matching training column names
        input_df = pd.DataFrame([car_specs])[FEATURE_COLS]

        # Generate raw continuous price prediction in EGP
        raw_price = float(self.model.predict(input_df)[0])

        return {
            "estimated_price_egp": _round_egp(raw_price),
            "fair_range_low_egp": _round_egp(raw_price * (1 - PRICE_RANGE_MARGIN)),
            "fair_range_high_egp": _round_egp(raw_price * (1 + PRICE_RANGE_MARGIN)),
        }
