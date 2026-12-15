"""
Regenerate the images used by the README and the GitHub social preview.

    uv run python scripts/make_assets.py

Needs the dev dependencies (matplotlib) and a trained model in models/.
Figures are drawn from the saved model on the same hold-out split used for training,
so they always match the numbers in models/metrics.json.
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle
from sklearn.model_selection import train_test_split

from car_pricing_ml.config import DATA_PATH, METRICS_PATH, MODEL_PATH, ROOT_DIR, TARGET
from car_pricing_ml.train import RANDOM_STATE

BG = "#0d1117"
PANEL = "#161b22"
BORDER = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
ACCENT = "#e3b341"
BLUE = "#58a6ff"
GREEN = "#3fb950"
FONT = "DejaVu Sans"
MONO = "DejaVu Sans Mono"


def holdout_predictions() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=df["brand"]
    )
    model = joblib.load(MODEL_PATH)
    out = X_test.copy()
    out["actual"] = y_test
    out["predicted"] = model.predict(X_test)
    out["ape"] = (out["predicted"] - out["actual"]).abs() / out["actual"] * 100
    return out


def results_figure(path: Path) -> None:
    data = holdout_predictions()
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    plt.rcParams.update({"font.family": FONT, "text.color": TEXT, "axes.labelcolor": MUTED})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 5.6), dpi=100)
    fig.patch.set_facecolor(BG)
    for ax in (left, right):
        ax.set_facecolor(PANEL)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
        ax.tick_params(colors=MUTED)

    # Predicted vs actual on a log scale so budget sedans and luxury SUVs are both readable
    lo, hi = data["actual"].min() * 0.85, data["actual"].max() * 1.15
    left.plot([lo, hi], [lo, hi], color=MUTED, lw=1.2, ls="--", label="perfect prediction")
    left.scatter(data["actual"], data["predicted"], s=14, color=ACCENT, alpha=0.55, lw=0)
    left.set_xscale("log")
    left.set_yscale("log")
    left.set_xlim(lo, hi)
    left.set_ylim(lo, hi)
    ticks = [250_000, 500_000, 1_000_000, 2_000_000, 4_000_000]
    for axis in (left.xaxis, left.yaxis):
        axis.set_ticks(ticks)
        axis.set_ticklabels([f"{t / 1e6:g}M" if t >= 1e6 else f"{t // 1000}k" for t in ticks])
    left.minorticks_off()
    left.set_xlabel("Actual price (EGP)")
    left.set_ylabel("Predicted price (EGP)")
    left.set_title(
        f"Hold-out predictions  ·  R² {metrics['r2']:.3f}  ·  MAPE {metrics['mape_pct']:.1f}%",
        color=TEXT,
        fontsize=13,
        pad=12,
    )
    left.legend(loc="upper left", frameon=False, labelcolor=MUTED)
    left.grid(color=BORDER, lw=0.5, alpha=0.6)

    # Error by brand; the count shows how much evidence is behind each bar
    by_brand = (
        data.groupby("brand")["ape"].agg(["mean", "size"]).sort_values("mean", ascending=True)
    )
    ypos = np.arange(len(by_brand))
    right.barh(ypos, by_brand["mean"], color=BLUE, height=0.65)
    right.set_yticks(ypos)
    right.set_yticklabels(by_brand.index, color=TEXT)
    for y, (mean, n) in enumerate(zip(by_brand["mean"], by_brand["size"], strict=True)):
        right.text(
            mean + 0.2,
            y,
            f"{mean:.1f}%  (n={n})",
            va="center",
            color=MUTED,
            fontsize=9,
            bbox={"facecolor": PANEL, "edgecolor": "none", "pad": 1.5},
            zorder=3,
        )
    right.axvline(metrics["mape_pct"], color=ACCENT, lw=1.2, ls="--")
    right.set_xlim(0, by_brand["mean"].max() * 1.35)
    right.set_xlabel("Mean absolute percentage error")
    right.set_title("Error by brand (hold-out set)", color=TEXT, fontsize=13, pad=12)
    right.grid(axis="x", color=BORDER, lw=0.5, alpha=0.6)
    right.set_axisbelow(True)

    fig.tight_layout(pad=2.0)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def social_preview(path: Path) -> None:
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1280)
    ax.set_ylim(640, 0)  # pixel coordinates, y grows downward
    ax.axis("off")

    ax.add_patch(Rectangle((0, 0), 15, 640, color=ACCENT, lw=0))
    ax.text(80, 118, "Car Pricing ML", fontsize=50, fontweight="bold", color=TEXT, family=FONT)
    ax.add_patch(Rectangle((80, 172), 91, 5, color=ACCENT, lw=0))
    ax.text(
        80,
        222,
        "Fair market prices for\nused cars in Egypt, from\nthe terminal or a web app.",
        fontsize=17,
        color=MUTED,
        family=FONT,
        va="top",
        linespacing=1.45,
    )

    x = 80
    for label, width in [("Python 3.14", 148), ("scikit-learn", 144), ("Streamlit", 118)]:
        ax.add_patch(
            FancyBboxPatch(
                (x, 460),
                width,
                42,
                boxstyle="round,pad=0,rounding_size=21",
                fc="none",
                ec=ACCENT,
                lw=1.4,
            )
        )
        ax.text(
            x + width / 2,
            482,
            label,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color=TEXT,
            family=FONT,
        )
        x += width + 12
    ax.text(80, 566, "github.com/GLAJK/car-pricing-ml", fontsize=16, color=MUTED, family=MONO)

    # Terminal window
    ax.add_patch(
        FancyBboxPatch(
            (720, 200),
            480,
            320,
            boxstyle="round,pad=0,rounding_size=14",
            fc=PANEL,
            ec=BORDER,
            lw=1.5,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (721, 201),
            478,
            42,
            boxstyle="round,pad=0,rounding_size=13",
            fc="#1f262e",
            ec="none",
        )
    )
    for cx, color in [(747, "#ff5f56"), (773, "#ffbd2e"), (799, "#27c93f")]:
        ax.add_patch(plt.Circle((cx, 222), 7, color=color, lw=0))

    lines = [
        (278, [("$ ", BLUE), ("car-pricing-ml predict", TEXT)]),
        (316, [("    --brand Nissan --model Sunny", TEXT)]),
        (354, [("    --year 2023 --city Cairo ...", TEXT)]),
        (410, [("Estimated price : ", ACCENT), ("715,000 EGP", GREEN)]),
        (448, [("Negotiation band: ", ACCENT), ("683,000 - 747,000", GREEN)]),
        (486, [("                  EGP (±4.5%)", GREEN)]),
    ]
    char_w = 10.03  # one DejaVu Sans Mono character at 12 pt and 100 dpi (0.602 em)
    for y, parts in lines:
        cursor = 744
        for text, color in parts:
            ax.text(cursor, y, text, fontsize=12, color=color, family=MONO, va="center")
            cursor += char_w * len(text)

    fig.savefig(path, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    results_figure(ROOT_DIR / "docs" / "images" / "results.png")
    social_preview(ROOT_DIR / ".github" / "social-preview.png")
    print("Wrote docs/images/results.png and .github/social-preview.png")
