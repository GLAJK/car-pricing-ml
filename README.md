<div align="center">

# Car Pricing ML

**Estimate fair market prices for used cars in Egypt, from the terminal or a web app.**

Gradient boosting trained on 2,500 Egyptian listings. Understands Fabrika paint tiers, mileage, condition and governorate, and returns a negotiation range, not just a number.

[![CI](https://github.com/GLAJK/car-pricing-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/GLAJK/car-pricing-ml/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/GLAJK/car-pricing-ml)](https://github.com/GLAJK/car-pricing-ml/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](#requirements)

[Quick start](#quick-start) · [Usage](#usage) · [Results](#results) · [Dataset](#dataset) · [Troubleshooting](#troubleshooting) · [Changelog](CHANGELOG.md)

</div>

## Features

- **Built for the Egyptian market.** Paint status follows the Fabrika tiers buyers actually ask about (original paint, roof and trunk, repainted), and prices are rounded to the nearest 1,000 EGP.
- **A range, not just a point.** Every estimate comes with a ±4.5% negotiation band around it.
- **Three ways in.** A Streamlit app, a `predict` command for scripts, and a small Python class you can import.
- **Live and fast.** The app's estimate updates as you change any field, and its form opens before the model has finished loading.
- **Leak-free by construction.** Encoding and scaling live inside one scikit-learn pipeline, so cross-validation never sees the hold-out data.
- **Reproducible.** Fixed seeds and a locked environment: retraining gives the same metrics every time.
- **Fails clearly.** A missing model or missing vehicle feature produces a message that says what to run or fill in, not a stack trace.

## How it works

```mermaid
flowchart LR
    D[("egypt_car_prices_2026.csv")] --> S["80/20 split<br/>stratified by brand"]
    S --> T["Randomized search<br/>5-fold CV"]
    T --> M[("models/<br/>egypt_car_price_model.joblib")]
    M --> C(["car-pricing-ml predict"])
    M --> A(["car-pricing-ml app"])
```

The trained pipeline ships in `models/`, so you can run the app straight away. `car-pricing-ml train` rebuilds it from the CSV.

## Requirements

| | |
| --- | --- |
| **Python** | 3.14 or newer. [uv](https://docs.astral.sh/uv/) downloads it for you if it is missing. |
| **Tooling** | [uv](https://docs.astral.sh/uv/getting-started/installation/) |
| **Hardware** | Any modern machine. Retraining takes a few minutes on a single core and faster with more. |
| **Tested on** | Python 3.14 with the versions pinned in `uv.lock` |

## Quick start

```bash
git clone https://github.com/GLAJK/car-pricing-ml.git
cd car-pricing-ml
uv sync
uv run car-pricing-ml app
```

The app opens at <http://localhost:8501>. Run `uv run car-pricing-ml --help` for all commands.

<div align="center">

![The Streamlit app showing an estimate for a 2023 Toyota Corolla](docs/images/app.png)

</div>

## Usage

| Command | What it does |
| --- | --- |
| `car-pricing-ml app` | Launches the Streamlit app. The estimate updates live, and brand, model and body type are linked, so impossible combinations such as a Toyota Sunny cannot be chosen. |
| `car-pricing-ml predict ...` | Prices one car. All 12 features are required, and `--json` prints machine-readable output. |
| `car-pricing-ml train` | Tunes and retrains the model, prints the hold-out metrics, and writes `models/egypt_car_price_model.joblib` and `models/metrics.json`. |

### Price a car from the terminal

```bash
uv run car-pricing-ml predict \
  --brand Nissan --model Sunny --body-type Sedan \
  --year 2023 --mileage-km 40000 \
  --transmission Automatic --fuel-type Benzine --engine-cc 1500 \
  --condition "Used - Excellent" --paint-condition "Fabrika (Original Paint)" \
  --city Cairo --payment-method Cash
```

```text
Estimated price : 715,000 EGP
Negotiation band: 683,000 - 747,000 EGP (±4.5%)
```

Add `--json` to get the same three numbers as formatted JSON.

### Use it from Python

```python
from car_pricing_ml.predict import CarPricePredictor

predictor = CarPricePredictor()
predictor.predict(
    {
        "brand": "Toyota",
        "model": "Corolla",
        "body_type": "Sedan",
        "year": 2021,
        "mileage_km": 60000,
        "transmission": "Automatic",
        "fuel_type": "Benzine",
        "engine_cc": 1600,
        "condition": "Used - Good",
        "paint_condition": "Roof & Trunk Fabrika",
        "city": "Giza",
        "payment_method": "Cash",
    }
)
# {'estimated_price_egp': ..., 'fair_range_low_egp': ..., 'fair_range_high_egp': ...}
```

## Results

Scores on 500 listings the model never saw during training or tuning:

| Metric | Value |
| --- | --- |
| R² | 0.967 |
| Mean absolute error | 45,172 EGP |
| Root mean squared error | 91,898 EGP |
| Mean absolute percentage error | 4.41% |

<div align="center">

![Hold-out predictions and error by brand](docs/images/results.png)

</div>

### What the numbers do and do not say

- **The band is a typical miss, not a guarantee.** About 60% of hold-out listings fall inside the ±4.5% band, and about 93% fall within 10% of the true price. Both figures are recorded in `models/metrics.json`, and the app shows them under "How reliable is this estimate?".
- **Luxury makes are the weak spot.** BMW (19 listings in the dataset) and Mercedes-Benz (37) have the highest errors, and the BMW bar rests on only 4 test cars. Treat those estimates with extra caution.
- **Unseen values are tolerated, not understood.** A brand, model or city the model never saw does not crash it, but the estimate then ignores that feature.
- **It prices the market the data describes.** Used-car prices move quickly, so retrain on fresh listings before relying on it for a different period.

## Dataset

[`data/egypt_car_prices_2026.csv`](data/egypt_car_prices_2026.csv) holds 2,500 listings from 16 brands and 34 models, model years 2008 to 2026, priced from 225,000 to 3,795,000 EGP (median 790,000 EGP).

| Column | Type | Values |
| --- | --- | --- |
| `brand`, `model` | text | 16 brands, 34 models |
| `body_type` | text | Sedan, SUV, Crossover, Hatchback |
| `year` | number | 2008 to 2026 |
| `mileage_km` | number | 0 to 340,000 |
| `transmission` | text | Automatic, Manual, CVT, DCT |
| `fuel_type` | text | Benzine, Natural Gas, Hybrid |
| `engine_cc` | number | 1,200 to 4,000 |
| `condition` | ordered | Used - Needs Work < Used - Good < Used - Excellent < New |
| `paint_condition` | ordered | Repainted Exterior < Roof & Trunk Fabrika < Fabrika (Original Paint) |
| `city` | text | 12 governorates, from Cairo and Giza to Aswan and the Red Sea |
| `payment_method` | text | Cash, Installment |
| `price_egp` | number | **Target** |

<details>
<summary><b>Model details</b></summary>

<br>

| Stage | Choice |
| --- | --- |
| Numeric features | `year`, `mileage_km`, `engine_cc`, expanded with degree-2 polynomial terms (so age and mileage can interact), then standardized |
| Ordered categories | `condition` and `paint_condition` encoded as ranks, so the model knows original paint beats a respray |
| Other categories | One-hot encoded; unseen values are ignored at prediction time |
| Target | Trained on `log(1 + price)` and converted back, so a 3.5M EGP SUV does not dominate the errors of 300k EGP sedans |
| Model | scikit-learn `GradientBoostingRegressor` |
| Tuning | 20 random draws from a grid of trees, learning rate, depth, subsampling and leaf size, scored by 5-fold MAE |
| Split | 80/20, stratified by brand, seed 42 |

The chosen hyperparameters are stored in [`models/metrics.json`](models/metrics.json) after every training run.

</details>

## Project layout

```text
src/car_pricing_ml/
  config.py      paths, feature lists, category orderings, price rounding and band
  train.py       pipeline, tuning, evaluation and saving
  predict.py     CarPricePredictor: load the model and price one car
  cli.py         the car-pricing-ml command
app/             Streamlit app
.streamlit/       app theme and settings
data/            the listings CSV
models/          trained pipeline and its metrics
tests/           pytest suite
scripts/         regenerates the README figure and social preview
```

## Troubleshooting

| Symptom | Likely cause and fix |
| --- | --- |
| `Model artifact not found at ...` | `models/egypt_car_price_model.joblib` is missing. Run `uv run car-pricing-ml train`. |
| `Missing vehicle features: ...` | `predict()` was called without all 12 features. The message lists the ones to add. |
| `invalid choice` for `--condition` or `--paint-condition` | Use one of the exact values listed in [Dataset](#dataset) and quote it, for example `"Used - Good"`. |
| `ModuleNotFoundError: car_pricing_ml` | The app was started outside the project environment. Use `uv run car-pricing-ml app` instead of calling `streamlit` directly. |
| uv complains that Python 3.14 is required | Run `uv python install 3.14`, then `uv sync` again. |
| Retraining finishes with slightly different numbers | Library versions differ from `uv.lock`. Use `uv sync --locked` for identical results. |

Still stuck? [Open an issue](https://github.com/GLAJK/car-pricing-ml/issues/new/choose) with the terminal output.

## Notes

- Streamlit usage statistics are switched off for this project in `.streamlit/config.toml`.
- `models/*.joblib` is a Python pickle. Only load model files you trained yourself or that come from this repository: see [SECURITY.md](SECURITY.md).
- Prices are estimates for conversation and sanity-checking, not appraisals or financial advice.
- If you retrain and commit a new model, run `uv run python scripts/make_assets.py` so the figure above matches `models/metrics.json`.

## Development

```bash
uv sync                      # install runtime and dev dependencies
uv run ruff check .          # lint
uv run ruff format --check . # formatting
uv run pytest                # tests; they train a small model in a temp directory
```

CI runs the same checks on every push. Constants shared by training, prediction, the app and the tests live in [`config.py`](src/car_pricing_ml/config.py). See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request, and [SECURITY.md](SECURITY.md) to report a vulnerability.

## License

[MIT](LICENSE)
