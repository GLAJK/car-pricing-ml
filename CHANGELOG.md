# Changelog
 
All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).
 
## [Unreleased]
 
## [1.0.0] - 2026-12-15
 
First stable release. Hold-out R² 0.967 and MAPE 4.41% on 500 held-out listings.
 
### Added
 
- `car-pricing-ml` command with `train`, `predict` and `app` subcommands, plus `--version`; `predict --json` prints machine-readable output.
- Gradient boosting pipeline on log-transformed prices, with polynomial numeric features, ordered encoding for condition and paint status, and one-hot encoding for everything else, tuned by 5-fold randomized search.
- Negotiation band of ±4.5% around each estimate, rounded to 1,000 EGP.
- Streamlit app with a dark theme, a form on the left and a live result card on the right. The estimate updates as you change any field, and cascading brand, model and body-type selectors prevent impossible combinations. Defaults are Toyota, Used - Good and Cairo.
- The app shows the median and middle-half price of the chosen model, and a "How reliable is this estimate?" note built from the measured hold-out metrics.
- A fast-opening app: the form is drawn from the CSV with the standard library while pandas, scikit-learn and the model load in the background, so a first visit shows a usable form after about 2.6 s on a single-core machine.
- `car-pricing-ml app` starts from the project root so the Streamlit theme in `.streamlit/` is always found, and stops quietly on Ctrl+C.
- On WSL, `car-pricing-ml app` runs Streamlit headless, which avoids the `gio: Operation not supported` message, and listens on `localhost` only, since the app has no login. Set `STREAMLIT_SERVER_HEADLESS` or `STREAMLIT_SERVER_ADDRESS` to override.
- `models/metrics.json` with the hold-out metrics, the chosen hyperparameters, and how often the true price falls inside the negotiation band (59.6%) and within 10% (93.4%), written by every training run.
- A clear error for missing vehicle features and for a model that has not been trained yet, in the library, the CLI and the app.
- Tests for the dataset schema, domain rules (original paint and newer cars cost more), unseen categories, the command line, and app smoke tests including a check that the model dropdown follows the brand.
- Ruff linting and formatting, GitHub Actions CI, Dependabot, a security policy, and issue and pull request templates.
- `scripts/make_assets.py` to regenerate the README figure and the social preview.
- Streamlit usage statistics are switched off for this project in `.streamlit/config.toml`.
 
