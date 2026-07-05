from __future__ import annotations

from pathlib import Path

import pandas as pd

from credit_recourse.paths import resolve_experiment_path


UCI_GERMAN_COLUMNS = [
    "checking_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment_since",
    "installment_rate",
    "personal_status",
    "other_parties",
    "residence_since",
    "property_magnitude",
    "age",
    "other_payment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "own_telephone",
    "foreign_worker",
    "class",
]


def _candidate_paths() -> list[Path]:
    external = resolve_experiment_path("data/external")
    return [
        external / "german_credit.csv",
        external / "german_credit_data.csv",
        external / "german.data",
    ]


def load_german_credit() -> pd.DataFrame:
    for path in _candidate_paths():
        if not path.exists():
            continue

        if path.suffix == ".csv":
            frame = pd.read_csv(path)
        else:
            frame = pd.read_csv(path, sep=r"\s+", header=None, names=UCI_GERMAN_COLUMNS)

        return standardize_german_credit(frame)

    searched = "\n".join(str(path) for path in _candidate_paths())
    raise FileNotFoundError(
        "German Credit dataset not found. Expected one of:\n"
        f"{searched}\n"
        "Place the raw dataset in experiments/data/external/ before running the pipeline."
    )


def standardize_german_credit(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = frame.copy()

    if "Risk" in renamed.columns and "class" not in renamed.columns:
        renamed = renamed.rename(columns={"Risk": "class"})
    if "target" in renamed.columns and "class" not in renamed.columns:
        renamed = renamed.rename(columns={"target": "class"})

    if "class" not in renamed.columns:
        raise ValueError("German Credit dataset must contain a target column named 'class'.")

    class_series = renamed["class"].astype(str).str.strip().str.lower()
    mapping = {
        "good": 1,
        "bad": 0,
        "1": 1,
        "2": 0,
    }
    renamed["class"] = class_series.map(mapping)

    if renamed["class"].isna().any():
        invalid_values = sorted(frame["class"].astype(str).unique().tolist())
        raise ValueError(
            "German Credit target column contained unexpected labels. "
            f"Observed values: {invalid_values}"
        )

    renamed["class"] = renamed["class"].astype(int)
    return renamed
