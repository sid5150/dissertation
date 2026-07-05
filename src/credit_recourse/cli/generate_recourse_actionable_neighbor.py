from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from credit_recourse.actionability import load_actionability_table
from credit_recourse.config import load_json_config
from credit_recourse.data.german_credit import load_german_credit
from credit_recourse.data.heloc import load_heloc
from credit_recourse.data.preprocessing import fit_model_pipeline
from credit_recourse.models.baselines import build_model
from credit_recourse.paths import resolve_experiment_path
from credit_recourse.recourse.actionable_neighbor import generate_actionable_neighbor_recourse
from credit_recourse.utils.io import write_json


def load_dataset(name: str):
    if name == "german_credit":
        return load_german_credit()
    if name == "heloc":
        return load_heloc()
    raise ValueError(f"Unsupported dataset: {name}")


def run(config_path: str | Path) -> dict[str, Any]:
    config = load_json_config(config_path)
    frame = load_dataset(config["dataset"]["name"])
    dataset_config = config["dataset"]
    target_column = dataset_config["target_column"]
    actionability_table = load_actionability_table(resolve_experiment_path(config["actionability_table_path"]))
    allowed_categories = set(config.get("allowed_actionability_categories", [])) or None

    estimator = build_model(config["model"]["name"], config["model"].get("params", {}))
    pipeline, X_train, X_test, y_train, y_test, metadata = fit_model_pipeline(
        frame,
        target_column,
        estimator,
        test_size=dataset_config.get("test_size", 0.2),
        random_state=dataset_config.get("random_state", 42),
    )
    predicted_test = pipeline.predict(X_test)

    recommendations = generate_actionable_neighbor_recourse(
        pipeline=pipeline,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        predicted_test=predicted_test,
        actionability_table=actionability_table,
        sample_size=config.get("sample_size"),
        max_candidates=config.get("max_candidates", 50),
        allowed_actionability_categories=allowed_categories,
    )

    output = {
        "dataset": config["dataset"]["name"],
        "model": config["model"]["name"],
        "method": "actionability_aware_plausible_neighbor",
        "sample_size": config.get("sample_size"),
        "dataset_split": {
            "test_size": dataset_config.get("test_size", 0.2),
            "random_state": dataset_config.get("random_state", 42),
        },
        "model_params": config["model"].get("params", {}),
        "allowed_actionability_categories": sorted(allowed_categories) if allowed_categories else None,
        "feature_counts": {
            "numeric": len(metadata["numeric_features"]),
            "categorical": len(metadata["categorical_features"]),
        },
        "recommendations": recommendations,
    }
    write_json(resolve_experiment_path(config["output_path"]), output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate actionability-aware plausible-neighbor recourse outputs."
    )
    parser.add_argument("--config", required=True, help="Path to the experiment JSON config file.")
    args = parser.parse_args()

    output = run(args.config)
    print(
        "Saved recourse comparator outputs for "
        f"{output['dataset']} using {output['model']}."
    )


if __name__ == "__main__":
    main()
