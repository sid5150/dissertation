from __future__ import annotations

from typing import Any

import pandas as pd

from credit_recourse.actionability import actionability_lookup, immutable_features
from credit_recourse.models.baselines import require_sklearn


CATEGORY_WEIGHTS = {
    "directly_actionable": 1.0,
    "conditionally_actionable": 3.0,
    "high_effort": 5.0,
    "immutable": 1000.0,
    "non_actionable_derived": 8.0,
    "unknown": 4.0,
}

ALLOWED_ACTIONABILITY_CATEGORIES = {
    "directly_actionable",
    "conditionally_actionable",
    "high_effort",
}

CATEGORY_PRIORITY = {
    "directly_actionable": 0,
    "conditionally_actionable": 1,
    "high_effort": 2,
    "immutable": 9,
    "non_actionable_derived": 9,
    "unknown": 8,
}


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


def _candidate_score(changed_features: list[dict[str, Any]], transformed_distance: float) -> float:
    category_penalty = 0.0
    for feature in changed_features:
        category_penalty += CATEGORY_WEIGHTS.get(feature["actionability_category"], CATEGORY_WEIGHTS["unknown"])

    sparsity_penalty = 0.75 * len(changed_features)
    return float((0.1 * transformed_distance) + category_penalty + sparsity_penalty)


def _ordered_allowed_changes(
    source_row: pd.Series,
    donor_row: pd.Series,
    actionability_map: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    changed = _changed_features(source_row, donor_row, actionability_map)
    allowed = [
        feature
        for feature in changed
        if feature["actionability_category"] in ALLOWED_ACTIONABILITY_CATEGORIES
    ]
    allowed.sort(
        key=lambda feature: (
            CATEGORY_PRIORITY.get(feature["actionability_category"], CATEGORY_PRIORITY["unknown"]),
            feature["feature"],
        )
    )
    return allowed


def generate_actionable_neighbor_recourse(
    pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    predicted_test,
    actionability_table: pd.DataFrame,
    sample_size: int | None = None,
    max_candidates: int = 50,
    allowed_actionability_categories: set[str] | None = None,
) -> list[dict[str, Any]]:
    require_sklearn()
    from sklearn.neighbors import NearestNeighbors

    actionability_map = actionability_lookup(actionability_table)
    immutable = [name for name in immutable_features(actionability_table) if name in X_train.columns]
    allowed_categories = allowed_actionability_categories or ALLOWED_ACTIONABILITY_CATEGORIES

    negative_cases = X_test.loc[predicted_test == 0].copy()
    if sample_size is not None:
        negative_cases = negative_cases.head(sample_size)

    positive_pool = X_train.loc[y_train == 1].copy()
    transformed_positive = pipeline.named_steps["preprocessor"].transform(positive_pool)
    global_knn = None
    if immutable:
        global_knn = None
    else:
        global_knn = NearestNeighbors(
            n_neighbors=min(max_candidates, len(positive_pool)),
            metric="euclidean",
        )
        global_knn.fit(transformed_positive)

    recommendations: list[dict[str, Any]] = []
    for case_index, row in negative_cases.iterrows():
        candidate_pool = positive_pool
        candidate_vectors = transformed_positive
        immutable_match = True

        if immutable:
            mask = pd.Series(True, index=candidate_pool.index)
            for feature in immutable:
                mask &= candidate_pool[feature].eq(row[feature])
            filtered = candidate_pool.loc[mask]
            if not filtered.empty:
                candidate_pool = filtered
                candidate_vectors = pipeline.named_steps["preprocessor"].transform(candidate_pool)
            else:
                immutable_match = False

        row_vector = pipeline.named_steps["preprocessor"].transform(pd.DataFrame([row]))
        if global_knn is not None and candidate_pool is positive_pool:
            euclidean_distances, ranked_candidate_positions = global_knn.kneighbors(row_vector)
            euclidean_distances = euclidean_distances[0]
            ranked_candidate_positions = ranked_candidate_positions[0]
        else:
            knn = NearestNeighbors(
                n_neighbors=min(max_candidates, len(candidate_pool)),
                metric="euclidean",
            )
            knn.fit(candidate_vectors)
            euclidean_distances, ranked_candidate_positions = knn.kneighbors(row_vector)
            euclidean_distances = euclidean_distances[0]
            ranked_candidate_positions = ranked_candidate_positions[0]

        best_score = None
        best_changed = None
        best_distance = None
        best_candidate = None

        for rank, idx in enumerate(ranked_candidate_positions):
            candidate_row = candidate_pool.iloc[int(idx)]
            donor_distance = float(euclidean_distances[int(rank)])
            ordered_changes = _ordered_allowed_changes(row, candidate_row, actionability_map)
            ordered_changes = [
                feature for feature in ordered_changes if feature["actionability_category"] in allowed_categories
            ]

            if not ordered_changes:
                continue

            working_row = row.copy()
            candidate_profiles: list[pd.Series] = []
            applied_changes: list[dict[str, Any]] = []
            progressive_changes: list[list[dict[str, Any]]] = []
            for change in ordered_changes:
                feature = change["feature"]
                working_row[feature] = candidate_row[feature]
                applied_changes.append(change)
                candidate_profiles.append(working_row.copy())
                progressive_changes.append(list(applied_changes))

            predicted_sequence = pipeline.predict(pd.DataFrame(candidate_profiles))
            for predicted, change_set, candidate_profile in zip(
                predicted_sequence,
                progressive_changes,
                candidate_profiles,
                strict=False,
            ):
                if int(predicted) == 1:
                    score = _candidate_score(change_set, donor_distance)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_changed = list(change_set)
                        best_distance = donor_distance
                        best_candidate = candidate_profile.copy()
                    break

        if best_candidate is None or best_changed is None or best_score is None:
            fallback_idx = int(ranked_candidate_positions[0])
            fallback_row = candidate_pool.iloc[fallback_idx]
            best_changed = _ordered_allowed_changes(row, fallback_row, actionability_map)
            best_changed = [
                feature for feature in best_changed if feature["actionability_category"] in allowed_categories
            ]
            best_candidate = row.copy()
            for change in best_changed:
                best_candidate[change["feature"]] = fallback_row[change["feature"]]
            best_distance = float(euclidean_distances[0])
            best_score = _candidate_score(best_changed, best_distance)

        immutable_violations = [feature for feature in immutable if row[feature] != best_candidate[feature]]
        predicted_recommendation = int(pipeline.predict(pd.DataFrame([best_candidate]))[0])

        recommendations.append(
            {
                "case_index": _to_python(case_index),
                "immutable_match_filter_succeeded": immutable_match,
                "predicted_outcome_before": 0,
                "predicted_outcome_after": predicted_recommendation,
                "num_changed_features": len(best_changed),
                "immutable_violations": immutable_violations,
                "selection_score": float(best_score),
                "transformed_distance": best_distance,
                "changed_features": best_changed,
            }
        )

    return recommendations
