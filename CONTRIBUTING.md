# Contributing

Thanks for taking an interest in Car Pricing ML. Bug reports and focused pull requests are welcome.

## Reporting a problem

Open an issue with the bug report form. It asks for the version, your Python version and the full terminal output, which is usually enough to reproduce a problem. Security problems belong in a private report: see [SECURITY.md](SECURITY.md).

## Making a change

1. Fork the repository and create a branch from `main`.
2. Install the dependencies with `uv sync`.
3. Make the change, keeping it focused on one thing.
4. Run the checks:

   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run pytest
   ```

5. Add a line to [CHANGELOG.md](CHANGELOG.md) and open a pull request.

## Guidelines

- Feature names, category orderings and file paths live in [`config.py`](src/car_pricing_ml/config.py). Change them there so training, prediction, the app and the tests stay in sync.
- Code that changes the model or its data must say what happened to the hold-out metrics. Run `uv run car-pricing-ml train` and include the printed numbers in the pull request.
- If you retrain and commit a new `models/` artifact, also run `uv run python scripts/make_assets.py` so the README figures match.
- Tests must not write to the real `models/` directory; train a small model in a temporary directory instead, as `tests/test_pipeline.py` does. The app tests only read the shipped model.
- To work on the app with live reload, run `uv run streamlit run app/streamlit_app.py` from the project root. Keep imports of pandas and scikit-learn out of the top of `app/streamlit_app.py`: they are loaded in the background on purpose so the page opens quickly.
- Commit messages are short and in the imperative mood, for example `Add diesel fuel type`.
