from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

from credit_recourse.paths import resolve_experiment_path


def _candidate_paths() -> list[Path]:
    external = resolve_experiment_path("data/external")
    return [
        external / "heloc.csv",
        external / "HELOC.csv",
        external / "fico_heloc.csv",
        external / "heloc.arff",
    ]


def load_heloc() -> pd.DataFrame:
    for path in _candidate_paths():
        if not path.exists():
            continue

        if path.suffix == ".arff":
            data, _ = arff.loadarff(path)
            frame = pd.DataFrame(data)
        else:
            frame = pd.read_csv(path)

        return standardize_heloc(frame)

    searched = "\n".join(str(path) for path in _candidate_paths())
    raise FileNotFoundError(
        "HELOC dataset not found. Expected one of:\n"
        f"{searched}\n"
        "Place the raw dataset in experiments/data/external/ before running the pipeline."
    )


def standardize_heloc(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = frame.copy()

    if "RiskPerformance" in renamed.columns and "class" not in renamed.columns:
        renamed = renamed.rename(columns={"RiskPerformance": "class"})

    if "class" not in renamed.columns:
        raise ValueError("HELOC dataset must contain a target column named 'class' or 'RiskPerformance'.")

    class_series = renamed["class"].apply(
        lambda value: value.decode("utf-8") if isinstance(value, (bytes, bytearray)) else value
    )
    class_series = class_series.astype(str).str.strip().str.lower()
    mapping = {
        "good": 1,
        "bad": 0,
        "1": 1,
        "0": 0,
    }
    renamed["class"] = class_series.map(mapping)
    if renamed["class"].isna().any():
        invalid_values = sorted(frame["class"].astype(str).unique().tolist())
        raise ValueError(
            "HELOC target column contained unexpected labels. "
            f"Observed values: {invalid_values}"
        )
    renamed["class"] = renamed["class"].astype(int)

    feature_columns = [column for column in renamed.columns if column != "class"]
    renamed[feature_columns] = renamed[feature_columns].replace(-9, np.nan)
    return renamed
