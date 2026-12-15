"""
Command-line interface for car-pricing-ml.

    car-pricing-ml train      train the model and save it to models/
    car-pricing-ml predict    price one car from the command line
    car-pricing-ml app        launch the Streamlit web app
"""

import argparse
import json
import os
import platform
import subprocess
import sys
from collections.abc import Sequence

from car_pricing_ml import __version__
from car_pricing_ml.config import (
    APP_PATH,
    CONDITION_ORDER,
    MODEL_PATH,
    PAINT_ORDER,
    PRICE_RANGE_MARGIN,
    ROOT_DIR,
)

# (feature, type, help). Every feature is required so a price is never a silent guess.
_PREDICT_FLAGS: list[tuple[str, type, str]] = [
    ("brand", str, "manufacturer, e.g. Toyota"),
    ("model", str, "model name, e.g. Corolla"),
    ("body_type", str, "Sedan, SUV, Crossover or Hatchback"),
    ("year", int, "model year, e.g. 2021"),
    ("mileage_km", int, "odometer reading in km"),
    ("transmission", str, "Automatic, Manual, CVT or DCT"),
    ("fuel_type", str, "Benzine, Natural Gas or Hybrid"),
    ("engine_cc", int, "engine capacity in cc, e.g. 1600"),
    ("condition", str, "overall condition"),
    ("paint_condition", str, "paint status"),
    ("city", str, "governorate, e.g. Cairo"),
    ("payment_method", str, "Cash or Installment"),
]
_CHOICES = {"condition": CONDITION_ORDER, "paint_condition": PAINT_ORDER}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="car-pricing-ml",
        description="Estimate fair market prices for used cars in Egypt.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    commands.add_parser("train", help="train the model and save it to models/")
    commands.add_parser("app", help="launch the Streamlit web app")

    predict = commands.add_parser("predict", help="estimate the price of one car")
    for name, kind, help_text in _PREDICT_FLAGS:
        predict.add_argument(
            f"--{name.replace('_', '-')}",
            dest=name,
            type=kind,
            required=True,
            choices=_CHOICES.get(name),
            help=help_text,
        )
    predict.add_argument("--json", action="store_true", help="print the result as JSON")
    return parser


def _cmd_train() -> int:
    from car_pricing_ml.train import run_training

    run_training()
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    from car_pricing_ml.predict import CarPricePredictor

    specs = {name: getattr(args, name) for name, _, _ in _PREDICT_FLAGS}
    try:
        result = CarPricePredictor().predict(specs)
    except FileNotFoundError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        band = f"{PRICE_RANGE_MARGIN * 100:.1f}".rstrip("0").rstrip(".")
        print(f"Estimated price : {result['estimated_price_egp']:,} EGP")
        print(
            f"Negotiation band: {result['fair_range_low_egp']:,} - "
            f"{result['fair_range_high_egp']:,} EGP (±{band}%)"
        )
    return 0


def _is_wsl() -> bool:
    """True when running inside Windows Subsystem for Linux."""
    return "WSL_DISTRO_NAME" in os.environ or "microsoft" in platform.release().lower()


def _cmd_app() -> int:
    if not APP_PATH.exists():
        print(f"error: Streamlit app not found at '{APP_PATH}'.", file=sys.stderr)
        return 1
    if not MODEL_PATH.exists():
        print(
            f"error: Model artifact not found at '{MODEL_PATH}'. "
            "Run `uv run car-pricing-ml train` first.",
            file=sys.stderr,
        )
        return 1

    env = os.environ.copy()
    if _is_wsl():
        # WSL has no desktop to open a browser in, so Streamlit's auto-open only prints a
        # "gio: Operation not supported" error. Open http://localhost:8501 in Windows instead.
        env.setdefault("STREAMLIT_SERVER_HEADLESS", "true")
        # Headless mode makes Streamlit advertise Network and External URLs, and the app has
        # no login, so listen on this machine only. Windows reaches WSL's localhost directly.
        env.setdefault("STREAMLIT_SERVER_ADDRESS", "localhost")

    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(APP_PATH)], env=env, cwd=ROOT_DIR
    )
    try:
        return server.wait()
    except KeyboardInterrupt:
        # Ctrl+C reaches Streamlit too, so give it a moment to shut down on its own
        # and exit quietly: stopping a server this way is normal, not an error.
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.terminate()
            server.wait()
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        return _cmd_train()
    if args.command == "predict":
        return _cmd_predict(args)
    return _cmd_app()


if __name__ == "__main__":
    sys.exit(main())
