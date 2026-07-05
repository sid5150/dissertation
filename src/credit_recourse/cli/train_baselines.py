from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from credit_recourse.config import load_json_config
from credit_recourse.data.german_credit import load_german_credit
from credit_recourse.data.heloc import load_heloc
from credit_recourse.data.preprocessing import build_tabular_preprocessor, split_frame
from credit_recourse.evaluation.classification import classification_metrics
from credit_recourse.models.baselines import build_model, require_sklearn
from credit_recourse.paths import resolve_experiment_path
from credit_recourse.utils.io import write_json


def load_dataset(dataset_name: str) -> pd.DataFrame:
    if dataset_name == "german_credit":
        return load_german_credit()
    if dataset_name == "heloc":
        return load_heloc()
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def _fit_and_score(frame: pd.DataFrame, dataset_config: dict[str, Any], model_config: dict[str, Any]) -> dict[str, Any]:
    require_sklearn()
    from sklearn.pipeline import Pipeline

    target_column = dataset_config["target_column"]
    X_train, X_test, y_train, y_test = split_frame(
        frame,
        target_column=target_column,
        test_size=dataset_config["test_size"],
        random_state=dataset_config["random_state"],
    )

    X = frame.drop(columns=[target_column])
    preprocessor, numeric, categorical = build_tabular_preprocessor(frame, target_column)
    estimator = build_model(model_config["name"], model_config.get("params", {}))
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    y_score = None
    model = pipeline.named_steps["model"]
    if hasattr(model, "predict_proba"):
        y_score = pipeline.predict_proba(X_test)[:, 1]

    return {
        "model_name": model_config["name"],
        "metrics": classification_metrics(y_test, y_pred, y_score),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_counts": {
            "raw_total": int(X.shape[1]),
            "numeric": int(len(numeric)),
            "categorical": int(len(categorical)),
        },
    }


def run(config_path: str | Path) -> dict[str, Any]:
    config = load_json_config(config_path)
    dataset_config = config["dataset"]
    frame = load_dataset(dataset_config["name"])

    results = {
        "dataset": {
            "name": dataset_config["name"],
            "rows": int(frame.shape[0]),
            "columns": int(frame.shape[1]),
            "target_column": dataset_config["target_column"],
            "target_distribution": frame[dataset_config["target_column"]].value_counts().sort_index().to_dict(),
        },
        "models": [],
    }

    for model_config in config["models"]:
        results["models"].append(_fit_and_score(frame, dataset_config, model_config))

    output_path = resolve_experiment_path(config["outputs"]["metrics_path"])
    write_json(output_path, results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline credit models for the dissertation.")
    parser.add_argument("--config", required=True, help="Path to the experiment JSON config file.")
    args = parser.parse_args()

    results = run(args.config)
    print(f"Saved baseline metrics for {results['dataset']['name']}.")


if __name__ == "__main__":
    main()
