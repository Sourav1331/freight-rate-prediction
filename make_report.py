"""Create the assessment PDF from the measured results and the official chart."""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from freight_model import MODEL_NAMES


INK = "#192F35"
TEAL = "#075F60"
MUTED = "#465E63"
LINE = "#CDDCDA"
PALE = "#E3F2EE"
RUST = "#A1472D"
LEFT, RIGHT = 0.082, 0.918


def rule(fig, y):
    fig.add_artist(Line2D([LEFT, RIGHT], [y, y], transform=fig.transFigure, color=LINE, lw=0.8))


def page(number, title):
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    fig.text(LEFT, 0.951, "FREIGHT RATE PREDICTION", fontsize=9, color=TEAL, weight="bold")
    fig.text(RIGHT, 0.951, "Machine learning assessment", ha="right", fontsize=9, color=MUTED)
    rule(fig, 0.934)
    fig.text(LEFT, 0.905, title, va="top", fontsize=23, family="DejaVu Serif", color=INK)
    rule(fig, 0.065)
    fig.text(LEFT, 0.041, "2025 load data", fontsize=8, color=MUTED)
    fig.text(RIGHT, 0.041, f"{number} / 3", ha="right", fontsize=8, color=MUTED)
    return fig


def heading(fig, y, title):
    fig.text(LEFT, y, title, va="top", fontsize=13, color=TEAL, weight="bold")


def paragraph(fig, y, value, width=96):
    fig.text(
        LEFT,
        y,
        textwrap.fill(value, width=width, break_long_words=False),
        va="top",
        fontsize=10.1,
        linespacing=1.40,
        color=INK,
    )


def table(fig, top, height, columns, rows, stops, highlight=None):
    for i, row in enumerate([columns, *rows]):
        y = top - i * height
        selected = highlight is not None and i > 0 and row[0] == highlight
        if i == 0 or selected:
            fig.add_artist(
                Rectangle(
                    (LEFT, y - height),
                    RIGHT - LEFT,
                    height,
                    transform=fig.transFigure,
                    fc=PALE if selected else "#EFF3F2",
                    ec="none",
                )
            )
        rule(fig, y - height)
        for value, x in zip(row, stops):
            fig.text(
                x,
                y - height / 2,
                str(value),
                va="center",
                fontsize=9.1,
                color=TEAL if selected else INK,
                weight="bold" if i == 0 or selected else "normal",
            )


def dollars(value):
    return f"${value:,.2f}"


def validation_page(pdf, development, winner, metrics):
    indexed = metrics.set_index(["split", "model"])
    test = indexed.loc[("Sep-Oct", winner)]
    baseline = indexed.loc[("Sep-Oct", "baseline")]
    fig = page(1, "Predicting the posted freight rate")
    model_label = MODEL_NAMES[winner].lower().replace(" + ", " with ")
    paragraph(
        fig,
        0.846,
        f"The {model_label} achieved the lowest pooled dollar error on two forward "
        "validation windows. The figures below come from a separate September–October holdout.",
    )
    for x, value, label in [
        (LEFT, dollars(test.mae_usd), "Mean absolute error"),
        (0.378, dollars(test.median_ae_usd), "Median absolute error"),
        (0.675, f"{test.wape_pct:.2f}%", "Weighted absolute % error"),
    ]:
        fig.text(x, 0.755, value, fontsize=25, color=TEAL)
        fig.text(x, 0.726, label, fontsize=9, color=MUTED)
    rule(fig, 0.697)
    heading(fig, 0.667, "How the time split works")
    first = indexed.loc[("May-Jun", winner)]
    second = indexed.loc[("Jul-Aug", winner)]
    paragraph(
        fig,
        0.627,
        f"The final loads fall in November–December. To match that horizon, January–April "
        f"({first.training_loads:,.0f} loads) predicted May–June ({first.evaluated_loads:,.0f}), "
        f"then January–June ({second.training_loads:,.0f}) predicted July–August ({second.evaluated_loads:,.0f}). "
        "Each fit learned its imputations, feature transformations and route history from earlier loads.",
    )
    heading(fig, 0.521, "Mean absolute error per load")
    rows = []
    for kind, label in MODEL_NAMES.items():
        a, b = indexed.loc[("May-Jun", kind)], indexed.loc[("Jul-Aug", kind)]
        pooled = np.average([a.mae_usd, b.mae_usd], weights=[a.evaluated_loads, b.evaluated_loads])
        rows.append([label, dollars(a.mae_usd), dollars(b.mae_usd), dollars(pooled)])
    table(
        fig,
        0.48,
        0.033,
        ["Model", "May–June", "July–August", "Pooled"],
        rows,
        [LEFT + 0.012, 0.49, 0.64, 0.805],
        MODEL_NAMES[winner],
    )
    heading(fig, 0.252, "Performance on the reserved months")
    gain = 100 * (1 - test.mae_usd / baseline.mae_usd)
    paragraph(
        fig,
        0.214,
        f"Training on {test.training_loads:,.0f} January–August loads and testing on all "
        f"{test.evaluated_loads:,.0f} September–October loads reduced MAE by {gain:.1f}% against the "
        f"{dollars(baseline.mae_usd)} baseline. RMSE was {dollars(test.rmse_usd)}. The largest 1% of "
        f"misses accounted for {test.top_1pct_error_share_pct:.0f}% of total absolute error. "
        f"The final fit used all {len(development):,} labeled loads.",
    )
    pdf.savefig(fig)
    plt.close(fig)


def data_page(pdf, development, loads, winner):
    fig = page(2, "Load characteristics and data quality")
    rpm = development["posted_rate"] / development["distance"]
    equipment = rpm.groupby(development["equipment"]).median()
    distance_corr = development["distance"].corr(development["posted_rate"], method="spearman")
    paragraph(
        fig,
        0.846,
        f"Distance had a {distance_corr:.2f} rank correlation with the total posted rate. Across labeled loads, "
        f"median prices per mile were {dollars(equipment['Dry Van'])} for dry vans, "
        f"{dollars(equipment['Flatbed'])} for flatbeds and {dollars(equipment['Reefer'])} for reefers.",
    )
    heading(fig, 0.751, "The quote signal changes direction")
    paragraph(
        fig,
        0.711,
        "The monthly rank correlation between quote_signal and the posted price per mile "
        "changed sign and fell close to zero in August. The prediction models exclude this field.",
    )
    months = development["date"].dt.to_period("M")
    correlations = []
    for month in sorted(months[development["date"] < "2025-09-01"].unique()):
        group = months == month
        rho = development.loc[group, "quote_signal"].corr(rpm[group], method="spearman")
        correlations.append((month.strftime("%b"), rho))
    ax = fig.add_axes([LEFT + 0.06, 0.482, RIGHT - LEFT - 0.075, 0.155])
    positions = np.arange(len(correlations))
    values = [v for _, v in correlations]
    ax.bar(positions, values, width=0.58, color=[TEAL if v >= 0 else RUST for v in values])
    ax.axhline(0, lw=0.7, color=MUTED)
    for i, value in enumerate(values):
        ax.text(
            i,
            value + (0.06 if value >= 0 else -0.06),
            f"{value:+.2f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=8,
            color=INK,
        )
    ax.set(
        xticks=positions,
        xticklabels=[m for m, _ in correlations],
        ylim=(-1.32, 1.32),
        yticks=[-1, 0, 1],
        ylabel="Spearman ρ",
    )
    ax.tick_params(length=0, labelsize=8, colors=MUTED)
    ax.spines[:].set_visible(False)
    heading(fig, 0.417, "Input checks and treatment")
    rows = [
        [
            "Negative weight",
            f"{development.weight.lt(0).sum():,}",
            f"{loads.weight.lt(0).sum():,}",
            "Use its magnitude, in pounds",
        ],
        [
            "Missing weight",
            f"{development.weight.isna().sum():,}",
            f"{loads.weight.isna().sum():,}",
            "Training median by equipment",
        ],
        [
            "Missing market index",
            f"{development.market_index.isna().sum():,}",
            f"{loads.market_index.isna().sum():,}",
            "Training market history",
        ],
    ]
    table(
        fig,
        0.374,
        0.031,
        ["Input issue", "Labeled", "Final", "Treatment"],
        rows,
        [LEFT + 0.012, 0.36, 0.474, 0.572],
    )
    heading(fig, 0.221, "How the selected model prices a load")
    if winner in ("spline", "lane", "seasonal_lane"):
        description = (
            "The model fits log dollars per mile using smooth distance, weight and geographic effects, "
            "equipment, the market index and calendar terms. Huber weighting reduces the influence of "
            "extreme prices during fitting. Every labeled price counts in evaluation."
        )
        if winner in ("lane", "seasonal_lane"):
            description += (
                " Repeated pickup–delivery pairs receive a bounded adjustment that shrinks toward zero "
                "for sparse routes. New routes use the geographic estimate."
            )
    elif winner == "trees":
        description = (
            "Gradient-boosted trees estimate dollars per mile from the load and calendar features, "
            "using absolute-error loss. Multiplying by distance gives the total posted rate."
        )
    else:
        description = (
            "The model multiplies the training median dollars per mile for the equipment type by distance."
        )
    paragraph(fig, 0.180, description)
    pdf.savefig(fig)
    plt.close(fig)


def december_page(pdf, chart, development, loads, december, winner, metrics, excluded):
    fig = page(3, "December on a fixed route")
    paragraph(
        fig,
        0.846,
        "A 32,000 lb dry van travels 360 miles from Lexington to Fort Wayne. The assessment supplies "
        "one row for each day of December 2025. Only the date changes across the 31 rows.",
    )
    ax = fig.add_axes([0.062, 0.488, 0.876, 0.294])
    ax.imshow(plt.imread(chart), interpolation="none")
    ax.set_axis_off()
    low = december.loc[december["predicted_rate"].idxmin()]
    high = december.loc[december["predicted_rate"].idxmax()]
    paragraph(
        fig,
        0.466,
        f"The scorer plotted model outputs ranging from {dollars(low.predicted_rate)} on "
        f"{pd.Timestamp(low.date):%b %d} to {dollars(high.predicted_rate)} on {pd.Timestamp(high.date):%b %d}.",
    )
    heading(fig, 0.389, "Where the daily estimates come from")
    if winner != "baseline":
        paragraph(
            fig,
            0.350,
            "The model looks up both cities’ coordinates in labeled history. The fixed input omits the "
            "market index, so the model uses the training median for that weekday over the last four weeks. "
            "Weekday and quarter-end effects come from the same model used for the final loads. The market fallback "
            "assumes that recent weekday conditions remain representative.",
        )
    else:
        paragraph(
            fig,
            0.350,
            "The equipment-and-distance baseline issues the same prediction every day for this load.",
        )
    heading(fig, 0.243, "Checks on incomplete inputs and new cities")
    subset = metrics.set_index(["split", "model"])
    sparse = subset.loc[("Chart fields only", winner)]
    transfer = subset.loc[("Unseen cities", winner)]
    known = set(development["pickup"]) | set(development["delivery"])
    new_count = (~loads["pickup"].isin(known) | ~loads["delivery"].isin(known)).sum()
    paragraph(
        fig,
        0.204,
        f"Using only the six chart fields on {sparse.evaluated_loads:,.0f} holdout loads gave an MAE of "
        f"{dollars(sparse.mae_usd)}. In a separate test, withholding {len(excluded)} cities from training "
        f"gave an MAE of {dollars(transfer.mae_usd)} on {transfer.evaluated_loads:,.0f} later loads touching "
        f"those cities. In the final inputs, {new_count:,} of {len(loads):,} loads touch a new city. "
        "Spotter holds the final posted rates and calculates the official accuracy.",
    )
    pdf.savefig(fig)
    plt.close(fig)


def write_report(path, chart, development, loads, december, winner, metrics, excluded):
    style = {"font.family": "DejaVu Sans", "text.parse_math": False, "pdf.fonttype": 42}
    metadata = {"Title": "Freight rate prediction assessment", "CreationDate": None}
    with plt.rc_context(style), PdfPages(path, metadata=metadata) as pdf:
        validation_page(pdf, development, winner, metrics)
        data_page(pdf, development, loads, winner)
        december_page(pdf, chart, development, loads, december, winner, metrics, excluded)
