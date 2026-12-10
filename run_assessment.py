"""Select a model, assess it on later loads, and rebuild the submission."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from freight_model import MODEL_NAMES, FreightModel


ROOT = Path(__file__).resolve().parent
CHART_FEATURES = ["pickup", "delivery", "distance", "equipment", "weight", "date"]
SELECTION_WINDOWS = [
    ("May-Jun", "2025-05-01", "2025-07-01"),
    ("Jul-Aug", "2025-07-01", "2025-09-01"),
]


def read_input(folder, name, **kwargs):
    for filename in (name, name.replace("-", "_")):
        if (folder / filename).is_file():
            return pd.read_csv(folder / filename, **kwargs)
    raise FileNotFoundError(f"Missing {name} in {folder}")


def split_at_dates(development, start, end):
    dates = development["date"]
    return development.loc[dates < start], development.loc[(dates >= start) & (dates < end)]


def evaluate(model, training_size, loads, split, features=None):
    actual = loads["posted_rate"].to_numpy()
    predicted = model.predict(loads if features is None else loads[features])
    error = np.abs(predicted - actual)
    tail_size = max(1, int(np.ceil(len(error) * 0.01)))
    return {
        "split": split,
        "model": model.kind,
        "training_loads": training_size,
        "evaluated_loads": len(loads),
        "mae_usd": error.mean(),
        "median_ae_usd": np.median(error),
        "rmse_usd": np.sqrt(np.mean(error**2)),
        "wape_pct": 100 * error.sum() / actual.sum(),
        "top_1pct_error_share_pct": 100 * np.sort(error)[-tail_size:].sum() / error.sum(),
    }


def validate_models(development):
    records = []
    for split, start, end in SELECTION_WINDOWS:
        train, future = split_at_dates(development, start, end)
        for kind in MODEL_NAMES:
            model = FreightModel(kind).fit(train)
            records.append(evaluate(model, len(train), future, split))
        print(f"Completed {split} comparison on {len(future):,} later loads.", flush=True)

    selection = pd.DataFrame(records)
    absolute_error = selection["mae_usd"] * selection["evaluated_loads"]
    pooled_mae = (
        absolute_error.groupby(selection["model"]).sum()
        / selection.groupby("model")["evaluated_loads"].sum()
    )
    winner = pooled_mae.idxmin()

    train, holdout = split_at_dates(development, "2025-09-01", "2025-11-01")
    selected = FreightModel(winner).fit(train)
    records.append(evaluate(selected, len(train), holdout, "Sep-Oct"))
    if winner != "baseline":
        baseline = FreightModel("baseline").fit(train)
        records.append(evaluate(baseline, len(train), holdout, "Sep-Oct"))
    records.append(evaluate(selected, len(train), holdout, "Chart fields only", CHART_FEATURES))

    # Simulate the eight new cities found in the final inputs. Choose names
    # without looking at prices, and remove every training load touching one.
    cities = sorted(set(train["pickup"]) | set(train["delivery"]))
    excluded = sorted(np.random.default_rng(42).choice(cities, size=8, replace=False).tolist())
    reduced = train.loc[~(train["pickup"].isin(excluded) | train["delivery"].isin(excluded))]
    new_city_loads = holdout.loc[holdout["pickup"].isin(excluded) | holdout["delivery"].isin(excluded)]
    transfer = FreightModel(winner).fit(reduced)
    records.append(evaluate(transfer, len(reduced), new_city_loads, "Unseen cities"))
    return winner, pd.DataFrame(records), excluded


def fill_template(template, loads, predictions):
    if template.columns.tolist() != ["load_id", "predicted_rate"]:
        raise ValueError("Unexpected validation prediction template columns")
    for ids in (template["load_id"], loads["load_id"]):
        if ids.hasnans or not ids.is_unique:
            raise ValueError("Each validation load and template row must have a unique ID")
    if set(template["load_id"]) != set(loads["load_id"]):
        raise ValueError("Template IDs differ from the validation loads")
    by_id = pd.Series(predictions, index=loads["load_id"])
    return template.assign(predicted_rate=template["load_id"].map(by_id).round(2))


def run(data_dir, output_dir):
    from make_report import write_report

    development = read_input(data_dir, "train-test.csv", parse_dates=["date"])
    loads = read_input(data_dir, "validation.csv", parse_dates=["date"])
    template = read_input(data_dir, "validation-predictions-template.csv")
    december = read_input(data_dir, "december-chart-inputs.csv")
    if development["load_id"].hasnans or not development["load_id"].is_unique:
        raise ValueError("Each development load needs a unique ID")
    if development["date"].isna().any() or loads["date"].isna().any():
        raise ValueError("A load date is missing or invalid")
    if development["date"].max() >= loads["date"].min():
        raise ValueError("Expected all final loads to follow the labeled development period")

    with threadpool_limits(limits=3):
        winner, metrics, excluded = validate_models(development)
        model = FreightModel(winner).fit(development)
        predictions = fill_template(template, loads, model.predict(loads))
        december = december.assign(predicted_rate=model.predict(december[CHART_FEATURES]).round(2))

    # Finish and validate a fresh set of artifacts before replacing any prior run.
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        results = stage / "scorer_results"
        results.mkdir()
        predictions.to_csv(stage / "validation_predictions.csv", index=False, float_format="%.2f")
        december_path = results / "december_chart_inputs.csv"
        december.to_csv(december_path, index=False, float_format="%.2f")
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "score.py"),
                "--predictions",
                "validation_predictions.csv",
                "--december-predictions",
                str(december_path.relative_to(stage)),
            ],
            cwd=stage,
            check=True,
        )
        metrics.to_csv(results / "validation_metrics.csv", index=False, float_format="%.6f")
        write_report(
            stage / "freight_rate_report.pdf",
            results / "candidate_december.png",
            development,
            loads,
            december,
            winner,
            metrics,
            excluded,
        )
        (output_dir / "scorer_results").mkdir(exist_ok=True)
        for artifact in (
            stage / "validation_predictions.csv",
            stage / "freight_rate_report.pdf",
            *results.iterdir(),
        ):
            artifact.replace(output_dir / artifact.relative_to(stage))
    holdout = metrics.loc[(metrics["split"] == "Sep-Oct") & (metrics["model"] == winner)].iloc[0]
    print(f"Selected {MODEL_NAMES[winner]}. September-October MAE: USD {holdout.mae_usd:.2f}.")
    print(f"Saved predictions and report to {output_dir}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT, help="Directory containing the four supplied CSV files"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT,
        help="Directory for the predictions, report and scorer output",
    )
    args = parser.parse_args()
    run(args.data_dir.resolve(), args.output_dir.resolve())
