# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Redesigned the Streamlit app: dark theme matching the project's look, a form on the left and a live result card on the right, and the estimate updates as you change any field instead of needing a button.
- The app is faster to open. The form is drawn from the CSV with the standard library while pandas, scikit-learn and the model load in the background, so on a first visit the form is usable after about 2.6 s instead of 3.3 s, and the price appears by itself at about 3.4 s instead of 4.0 s after a click. Median of four fresh starts on a single-core machine; later visits are about 1.8 s either way.
- Sensible defaults: Toyota, Used - Good, Cairo.
- The app shows the median and middle-half price of the chosen model and a "How reliable is this estimate?" note built from the measured hold-out metrics.
- `car-pricing-ml app` now starts from the project root so the Streamlit theme in `.streamlit/` is always found.

### Added

- Hold-out metrics now include how often the true price falls inside the negotiation band (59.6%) and within 10% (93.4%).
- App smoke tests that run in CI, including a check that the model dropdown follows the brand.
- Streamlit usage statistics are switched off for this project in `.streamlit/config.toml`.

### Fixed

- Pressing Ctrl+C to stop `car-pricing-ml app` no longer prints a Python traceback.
- On WSL, `car-pricing-ml app` no longer prints `gio: Operation not supported`; it runs Streamlit headless there, and an explicit `STREAMLIT_SERVER_HEADLESS` setting still wins.
- On WSL, `car-pricing-ml app` listens on `localhost` only instead of every network interface, since the app has no login. Set `STREAMLIT_SERVER_ADDRESS` to override.

## [1.0.0] - 2026-12-13

First stable release. Hold-out R² 0.967 and MAPE 4.41% on 500 held-out listings.

### Added

- `car-pricing-ml` command with `train`, `predict` and `app` subcommands, plus `--version`; `predict --json` prints machine-readable output.
- Gradient boosting pipeline on log-transformed prices, with polynomial numeric features, ordered encoding for condition and paint status, and one-hot encoding for everything else, tuned by 5-fold randomized search.
- Streamlit app with cascading brand, model and body-type selectors that prevent impossible combinations.
- Negotiation band of ±4.5% around each estimate, rounded to 1,000 EGP.
- `models/metrics.json` with the hold-out metrics and the chosen hyperparameters, written by every training run.
- A clear error for missing vehicle features and for a model that has not been trained yet, in the library, the CLI and the app.
- Tests for the dataset schema, domain rules (original paint and newer cars cost more), unseen categories and the command line.
- Ruff linting and formatting, GitHub Actions CI, Dependabot, a security policy, and issue and pull request templates.
- `scripts/make_assets.py` to regenerate the README figure and the social preview.

### Changed

- The `car-pricing-ml` entry point now runs the real command line instead of a placeholder.
- Estimate rounding and the ±4.5% margin are shared constants in `config.py` rather than literals in the predictor.
