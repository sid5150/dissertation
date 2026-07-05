from __future__ import annotations

import os
from typing import Any


def require_sklearn() -> None:
    # Avoid noisy loky core-detection warnings on macOS during local runs.
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    try:
        import sklearn  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for the baseline modelling pipeline. "
            "Install the packages listed in experiments/requirements.txt."
        ) from exc


def build_model(name: str, params: dict[str, Any]):
    require_sklearn()

    if name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(**params)

    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(**params)

    raise ValueError(f"Unsupported model name: {name}")
