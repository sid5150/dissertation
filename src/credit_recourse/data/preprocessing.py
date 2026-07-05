from __future__ import annotations

from typing import Any

import pandas as pd

from credit_recourse.models.baselines import require_sklearn


def build_tabular_preprocessor(frame: pd.DataFrame, target_column: str):
    require_sklearn()
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    features = frame.drop(columns=[target_column])
    categorical = features.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    numeric = [column for column in features.columns if column not in categorical]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ]
    )
    return preprocessor, numeric, categorical


def split_frame(frame: pd.DataFrame, target_column: str, test_size: float, random_state: int):
    require_sklearn()
    from sklearn.model_selection import train_test_split

    X = frame.drop(columns=[target_column])
    y = frame[target_column]

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def fit_model_pipeline(
    frame: pd.DataFrame,
    target_column: str,
    estimator,
    test_size: float = 0.2,
    random_state: int = 42,
):
    require_sklearn()
    from sklearn.pipeline import Pipeline

    X_train, X_test, y_train, y_test = split_frame(
        frame,
        target_column,
        test_size=test_size,
        random_state=random_state,
    )
    preprocessor, numeric, categorical = build_tabular_preprocessor(frame, target_column)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )
    pipeline.fit(X_train, y_train)

    metadata: dict[str, Any] = {
        "numeric_features": numeric,
        "categorical_features": categorical,
    }
    return pipeline, X_train, X_test, y_train, y_test, metadata
