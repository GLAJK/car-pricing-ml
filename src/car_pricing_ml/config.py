"""
Configuration module for car-pricing-ml.
Centralizes file paths, feature schemas, and domain-specific category rankings
so training, inference, UI, and tests stay 100% synchronized.
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

APP_PATH = ROOT_DIR / "app" / "streamlit_app.py"
DATA_PATH = ROOT_DIR / "data" / "egypt_car_prices_2026.csv"
MODEL_PATH = ROOT_DIR / "models" / "egypt_car_price_model.joblib"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"

TARGET = "price_egp"

NUMERIC_COLS = ["year", "mileage_km", "engine_cc"]

# Categorical text values that have a natural low-to-high quality ranking
ORDINAL_COLS = ["condition", "paint_condition"]

# Categorical text values with no inherent numerical order
NOMINAL_COLS = [
    "brand",
    "model",
    "body_type",
    "transmission",
    "fuel_type",
    "city",
    "payment_method",
]

CONDITION_ORDER = [
    "Used - Needs Work",  # 0
    "Used - Good",  # 1
    "Used - Excellent",  # 2
    "New",  # 3
]

PAINT_ORDER = [
    "Repainted Exterior",  # 0 (lowest resale value)
    "Roof & Trunk Fabrika",  # 1 (partially original paint)
    "Fabrika (Original Paint)",  # 2 (highest resale value)
]

# Every input the model needs, in the order the dataset stores them
FEATURE_COLS = NUMERIC_COLS + ORDINAL_COLS + NOMINAL_COLS

# Half-width of the negotiation band around the estimate. It matches the hold-out MAPE
# (about 4.4%), so roughly the typical miss is covered by the range.
PRICE_RANGE_MARGIN = 0.045

# Prices in Egypt are quoted in round thousands of EGP
PRICE_ROUNDING_EGP = 1_000
