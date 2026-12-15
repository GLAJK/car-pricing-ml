"""
Interactive Streamlit web app for car-pricing-ml.

Start-up is kept fast on purpose. The page is drawn from the CSV with the standard library
only, while pandas, scikit-learn and the trained model load in a background thread. By the
time a visitor has picked a car, the estimate is usually ready.
"""

import csv
import html
import json
import statistics
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor

import streamlit as st

from car_pricing_ml.config import (
    CONDITION_ORDER,
    DATA_PATH,
    METRICS_PATH,
    PAINT_ORDER,
    PRICE_RANGE_MARGIN,
)

st.set_page_config(page_title="Egypt Car Price Estimator", page_icon="🚗", layout="wide")

# Colours are translucent or inherited so the page stays readable in light and dark themes
STYLE = """
<style>
.block-container { max-width: 1120px; padding-top: 2.5rem; }
.eyebrow { color: #e3b341; font-weight: 700; font-size: .8rem; letter-spacing: .12em;
           text-transform: uppercase; }
.hero h1 { font-size: 2.4rem; line-height: 1.15; margin: .2rem 0 .5rem; padding: 0; }
.hero p { opacity: .75; max-width: 46rem; margin: 0 0 .9rem; }
.pill { display: inline-block; border: 1px solid #e3b341; border-radius: 999px;
        padding: .15rem .75rem; margin: 0 .4rem .4rem 0; font-size: .8rem; font-weight: 600; }
.price-card { border: 1px solid rgba(227,179,65,.55); border-radius: 14px;
              padding: 1.4rem 1.5rem 1.2rem; background: rgba(227,179,65,.07); }
.price-label { opacity: .7; font-size: .85rem; }
.price { font-size: 2.7rem; font-weight: 800; line-height: 1.15; margin: .1rem 0 1rem; }
.price small { font-size: 1.05rem; font-weight: 600; opacity: .7; }
.band-track { position: relative; height: 8px; border-radius: 99px; margin: .4rem 0 .5rem;
              background: linear-gradient(90deg, rgba(227,179,65,.25), #e3b341,
                                          rgba(227,179,65,.25)); }
.band-dot { position: absolute; left: 50%; top: 50%; width: 16px; height: 16px;
            transform: translate(-50%, -50%); border-radius: 50%; background: #e3b341;
            border: 3px solid #0d1117; }
.band-ends { display: flex; justify-content: space-between; font-weight: 600; }
.band-note { opacity: .65; font-size: .8rem; margin-top: .2rem; }
.stats { display: grid; grid-template-columns: 1fr 1.5fr .8fr; gap: .6rem; margin-top: .9rem; }
.stat { border: 1px solid rgba(128,128,128,.3); border-radius: 10px; padding: .6rem .8rem; }
.stat b { display: block; font-size: 1rem; line-height: 1.3; margin-bottom: .2rem;
          white-space: nowrap; }
.stat span { display: block; opacity: .65; font-size: .75rem; line-height: 1.3; }
.fine { opacity: .6; font-size: .78rem; margin-top: .6rem; }
</style>
"""


@st.cache_data
def load_catalog() -> dict:
    """Read the listings once, with the standard library only so the page paints fast."""
    prices_by_model: dict[tuple[str, str], list[int]] = defaultdict(list)
    options: dict[tuple[str, str], dict[str, set]] = defaultdict(lambda: defaultdict(set))
    cities: set[str] = set()
    years: list[int] = []

    with DATA_PATH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["brand"], row["model"])
            prices_by_model[key].append(int(row["price_egp"]))
            for field in ("body_type", "transmission", "fuel_type"):
                options[key][field].add(row[field])
            options[key]["engine_cc"].add(int(row["engine_cc"]))
            cities.add(row["city"])
            years.append(int(row["year"]))

    models: dict[str, dict[str, dict]] = defaultdict(dict)
    for (brand, model), prices in prices_by_model.items():
        models[brand][model] = {
            **{field: sorted(values) for field, values in options[(brand, model)].items()},
            "prices": sorted(prices),
        }
    return {
        "models": {brand: dict(sorted(found.items())) for brand, found in sorted(models.items())},
        "cities": sorted(cities),
        "year_range": (min(years), max(years)),
        "listings": len(years),
    }


@st.cache_data
def load_metrics() -> dict:
    """Hold-out metrics written by `car-pricing-ml train`; empty if they are not there."""
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}


def _load_predictor():
    # Imported here, not at the top, so pandas and scikit-learn never delay the first paint
    from car_pricing_ml.predict import CarPricePredictor

    return CarPricePredictor()


@st.cache_resource
def start_loading_model() -> Future:
    """Begin loading the model in the background; the same Future is shared by all sessions."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-loader").submit(
        _load_predictor
    )


def wait_for_predictor():
    future = start_loading_model()
    try:
        if not future.done():
            with st.spinner("Loading the model (first visit only)..."):
                return future.result()
        return future.result()
    except FileNotFoundError as error:
        start_loading_model.clear()  # try again on the next rerun, after the model is trained
        st.error(str(error))
        st.stop()


def egp(value: int) -> str:
    return f"{value:,}"


def thousands(value: float) -> str:
    return f"{round(value / 1000):,}k"


def price_card(result: dict[str, int]) -> str:
    return f"""
    <div class="price-card">
      <div class="price-label">Estimated fair market value</div>
      <div class="price">{egp(result["estimated_price_egp"])} <small>EGP</small></div>
      <div class="band-track"><div class="band-dot"></div></div>
      <div class="band-ends">
        <span>{egp(result["fair_range_low_egp"])}</span>
        <span>{egp(result["fair_range_high_egp"])}</span>
      </div>
      <div class="band-note">Negotiation band, ±{PRICE_RANGE_MARGIN:.1%} around the estimate</div>
    </div>
    """


def market_context(brand: str, model: str, prices: list[int]) -> str:
    """Where this model's listings sit, as plain context rather than a verdict."""
    if len(prices) >= 4:
        low, median, high = statistics.quantiles(prices, n=4, method="inclusive")
    else:
        low, median, high = min(prices), statistics.median(prices), max(prices)
    name = html.escape(f"{brand} {model}")
    return f"""
    <div class="stats">
      <div class="stat"><b>{egp(round(median))}</b><span>Median {name} listing</span></div>
      <div class="stat"><b>{thousands(low)} to {thousands(high)}</b>
        <span>Middle half of listings</span></div>
      <div class="stat"><b>{len(prices)}</b><span>Listings of this model</span></div>
    </div>
    <div class="fine">For comparison only: these figures are not adjusted for year,
    mileage, condition or paint.</div>
    """


def reliability_note(metrics: dict) -> str:
    if not metrics:
        return "Train the model to see its measured accuracy."
    parts = [
        f"On {metrics['test_rows']} listings the model had never seen, estimates were off by "
        f"{metrics['mape_pct']:.1f}% on average (R² {metrics['r2']:.3f})."
    ]
    if "within_band_pct" in metrics:
        parts.append(
            f"The true price fell inside the negotiation band for "
            f"{metrics['within_band_pct']:.0f}% of them, and within 10% for "
            f"{metrics['within_10pct_pct']:.0f}%."
        )
    parts.append(
        "Luxury makes such as BMW and Mercedes-Benz have few listings and are the least "
        "accurate. Treat the band as a typical miss, not a guarantee."
    )
    return " ".join(parts)


def default_index(options: list[str], preferred: str) -> int:
    return options.index(preferred) if preferred in options else 0


# Start loading the model right away; the form below is drawn while it loads
start_loading_model()
catalog = load_catalog()
metrics = load_metrics()

st.markdown(STYLE, unsafe_allow_html=True)

pills = [f"{catalog['listings']:,} listings", f"{len(catalog['models'])} brands"]
if metrics:
    pills = [f"R² {metrics['r2']:.2f}", f"{metrics['mape_pct']:.1f}% average error", *pills]
st.markdown(
    f"""
    <div class="hero">
      <div class="eyebrow">Used-car valuation · Egypt</div>
      <h1>Egypt Car Price Estimator</h1>
      <p>Gradient boosting trained on real Egyptian market specs, including Fabrika paint
      tiers, mileage and governorate. Change anything and the estimate updates.</p>
      {"".join(f'<span class="pill">{pill}</span>' for pill in pills)}
    </div>
    """,
    unsafe_allow_html=True,
)

form, result_column = st.columns([3, 2], gap="large")

with form:
    with st.container(border=True):
        st.markdown("##### Vehicle")
        brands = list(catalog["models"])
        left, right = st.columns(2)
        # Cascading dropdowns: options below are filtered by the brand and model chosen above,
        # so impossible combinations (such as "Toyota" with "Sunny") cannot be selected.
        brand = left.selectbox("Brand", brands, index=default_index(brands, "Toyota"))
        models = catalog["models"][brand]
        model = right.selectbox("Model", list(models))
        chosen = models[model]

        left, right = st.columns(2)
        body_type = left.selectbox("Body type", chosen["body_type"])
        engine_cc = right.selectbox("Engine capacity (cc)", chosen["engine_cc"])

        first_year, last_year = catalog["year_range"]
        left, right = st.columns(2)
        year = left.slider(
            "Model year", first_year, last_year, value=min(max(2023, first_year), last_year)
        )
        mileage_km = right.number_input(
            "Mileage (km)", min_value=0, max_value=400000, value=35000, step=1000, format="%d"
        )

        left, right = st.columns(2)
        transmission = left.selectbox("Transmission", chosen["transmission"])
        fuel_type = right.selectbox("Fuel type", chosen["fuel_type"])

    with st.container(border=True):
        st.markdown("##### Condition and sale")
        left, right = st.columns(2)
        # Reversed so the best options appear first
        conditions, paints = CONDITION_ORDER[::-1], PAINT_ORDER[::-1]
        condition = left.selectbox(
            "Overall condition", conditions, index=default_index(conditions, "Used - Good")
        )
        paint_condition = right.selectbox("Paint status", paints)
        left, right = st.columns(2)
        city = left.selectbox(
            "Governorate", catalog["cities"], index=default_index(catalog["cities"], "Cairo")
        )
        payment_method = right.radio("Payment method", ["Cash", "Installment"], horizontal=True)

with result_column:
    predictor = wait_for_predictor()
    result = predictor.predict(
        {
            "brand": brand,
            "model": model,
            "body_type": body_type,
            "year": year,
            "mileage_km": mileage_km,
            "transmission": transmission,
            "fuel_type": fuel_type,
            "engine_cc": engine_cc,
            "condition": condition,
            "paint_condition": paint_condition,
            "city": city,
            "payment_method": payment_method,
        }
    )
    st.markdown(price_card(result), unsafe_allow_html=True)
    st.markdown(market_context(brand, model, chosen["prices"]), unsafe_allow_html=True)
    with st.expander("How reliable is this estimate?"):
        st.write(reliability_note(metrics))
