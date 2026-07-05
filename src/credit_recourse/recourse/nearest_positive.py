from __future__ import annotations

from typing import Any

import pandas as pd

from credit_recourse.actionability import actionability_lookup, immutable_features
from credit_recourse.models.baselines import require_sklearn


def _to_python(value: Any):
    if hasattr(value, "item"):
        return value.item()
    return value


def _changed_features(source_row: pd.Series, target_row: pd.Series, actionability_map: dict[str, dict[str, str]]):
    changed = []
    for column in source_row.index:
        left = source_row[column]
        right = target_row[column]
        if pd.isna(left) and pd.isna(right):
            continue
        if left == right:
            continue

        metadata = actionability_map.get(column, {})
        changed.append(
            {
                "feature": column,
                "from": _to_python(left),
                "to": _to_python(right),
                "actionability_category": metadata.get("actionability_category", "unknown"),
            }
        )
    return changed


def generate_nearest_positive_recourse(
    pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    predicted_test,
    actionability_table: pd.DataFrame,
    sample_size: int | None = None,
) -> list[dict[str, Any]]:
    require_sklearn()
    from sklearn.neighbors import NearestNeighbors

    actionability_map = actionability_lookup(actionability_table)
    immutable = [name for name in immutable_features(actionability_table) if name in X_train.columns]

    negative_cases = X_test.loc[predicted_test == 0].copy()
    if sample_size is not None:
        negative_cases = negative_cases.head(sample_size)

    positive_pool = X_train.loc[y_train == 1].copy()
    transformed_positive_pool = pipeline.named_steps["preprocessor"].transform(positive_pool)

    recommendations: list[dict[str, Any]] = []
    for case_index, row in negative_cases.iterrows():
        candidates = positive_pool
        candidate_vectors = transformed_positive_pool
        immutable_match = True

        if immutable:
            mask = pd.Series(True, index=candidates.index)
            for feature in immutable:
                mask &= candidates[feature].eq(row[feature])
            filtered = candidates.loc[mask]
            if not filtered.empty:
                candidates = filtered
                candidate_vectors = pipeline.named_steps["preprocessor"].transform(candidates)
            else:
                immutable_match = False

        knn = NearestNeighbors(n_neighbors=1, metric="euclidean")
        knn.fit(candidate_vectors)
        row_vector = pipeline.named_steps["preprocessor"].transform(pd.DataFrame([row]))
        _, indices = knn.kneighbors(row_vector)
        neighbor_row = candidates.iloc[int(indices[0][0])]

        changed = _changed_features(row, neighbor_row, actionability_map)
        immutable_violations = [feature for feature in immutable if row[feature] != neighbor_row[feature]]
        predicted_recommendation = int(pipeline.predict(pd.DataFrame([neighbor_row]))[0])

        recommendations.append(
            {
                "case_index": _to_python(case_index),
                "immutable_match_filter_succeeded": immutable_match,
                "predicted_outcome_before": 0,
                "predicted_outcome_after": predicted_recommendation,
                "num_changed_features": len(changed),
                "immutable_violations": immutable_violations,
                "changed_features": changed,
            }
        )

    return recommendations

