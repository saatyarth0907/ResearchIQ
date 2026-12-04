"""Generate a new artifact only on explicit invocation; never overwrite by default."""

import argparse
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CSV_PATH, MODEL_PATH
from src.models.features import FEATURES, training_features


def train(data, cutoff=2018):
    frame = training_features(data)
    training, test = frame[frame.year <= cutoff], frame[frame.year > cutoff]
    if training.empty or test.empty:
        raise ValueError("Need observations on both sides of the chronological cutoff")
    pipeline = Pipeline(
        [
            (
                "preprocessing",
                ColumnTransformer(
                    [
                        ("numeric", StandardScaler(), FEATURES[1:]),
                        (
                            "country",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            ["country_code"],
                        ),
                    ]
                ),
            ),
            ("regression", Ridge(alpha=1.0)),
        ]
    )
    pipeline.fit(training[FEATURES], training.inflation)
    predictions = pipeline.predict(test[FEATURES])
    metrics = {
        "cutoff": cutoff,
        "training_rows": len(training),
        "test_rows": len(test),
        "ridge_mae": mean_absolute_error(test.inflation, predictions),
        "persistence_mae": mean_absolute_error(test.inflation, test.lag_1),
        "evaluation": "Rolling one-year-ahead holdout using observed past values; not multi-step",
    }
    return pipeline, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=str, default=str(CSV_PATH))
    parser.add_argument("--output", type=str, default=str(MODEL_PATH))
    parser.add_argument("--cutoff", type=int, default=2018)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    from pathlib import Path

    output = Path(args.output)
    if output.exists() and not args.overwrite:
        parser.error("Artifact exists; choose another output or explicitly use --overwrite")
    model, metrics = train(pd.read_csv(args.csv), args.cutoff)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
