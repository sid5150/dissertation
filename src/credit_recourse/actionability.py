from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_actionability_table(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def immutable_features(actionability_table: pd.DataFrame) -> list[str]:
    mask = actionability_table["actionability_category"].eq("immutable")
    return actionability_table.loc[mask, "feature"].tolist()


def actionability_lookup(actionability_table: pd.DataFrame) -> dict[str, dict[str, str]]:
    keyed: dict[str, dict[str, str]] = {}
    for record in actionability_table.to_dict(orient="records"):
        feature = record["feature"]
        keyed[feature] = record
    return keyed

