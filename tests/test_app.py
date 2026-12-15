"""Smoke tests for the Streamlit app, run headlessly with Streamlit's AppTest."""

import pytest
from streamlit.testing.v1 import AppTest

from car_pricing_ml.config import APP_PATH


@pytest.fixture(scope="module")
def app() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=90).run()


def _selectbox(app: AppTest, label: str):
    return next(box for box in app.selectbox if box.label == label)


def test_app_renders_without_errors(app: AppTest) -> None:
    assert not app.exception
    assert not app.error


def test_app_shows_a_price_estimate(app: AppTest) -> None:
    page = " ".join(block.value for block in app.markdown)
    assert "Estimated fair market value" in page
    assert "EGP" in page


def test_models_follow_the_selected_brand(app: AppTest) -> None:
    """Cascading dropdowns must not offer a model that the brand does not make."""
    _selectbox(app, "Brand").select("Nissan").run()
    nissan_models = list(_selectbox(app, "Model").options)

    _selectbox(app, "Brand").select("Toyota").run()
    toyota_models = list(_selectbox(app, "Model").options)

    assert "Sunny" in nissan_models
    assert "Sunny" not in toyota_models
    assert not app.exception
