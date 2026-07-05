from __future__ import annotations

from typing import Any


def _parents_by_feature(graph: dict[str, Any]) -> dict[str, list[str]]:
    parents: dict[str, list[str]] = {}
    for parent, child in graph["edges"]:
        parents.setdefault(child, []).append(parent)
    return parents


def score_recommendation_under_graph(
    recommendation: dict[str, Any],
    graph: dict[str, Any],
) -> dict[str, Any]:
    changed_features = recommendation.get("changed_features", [])
    changed_names = {feature["feature"] for feature in changed_features}
    parents = _parents_by_feature(graph)

    immutable_violations = recommendation.get("immutable_violations", [])
    non_actionable_changes = [
        feature["feature"]
        for feature in changed_features
        if feature["actionability_category"] == "non_actionable_derived"
    ]

    conditionally_incoherent = []
    high_effort_cautions = []
    for feature in changed_features:
        name = feature["feature"]
        category = feature["actionability_category"]
        parent_names = parents.get(name, [])
        changed_parents = [parent for parent in parent_names if parent in changed_names]

        if category == "conditionally_actionable" and parent_names and not changed_parents:
            conditionally_incoherent.append(name)
        if category == "high_effort" and parent_names and not changed_parents:
            high_effort_cautions.append(name)

    reasons = []
    if recommendation.get("predicted_outcome_after") != 1:
        reasons.append("prediction_not_flipped")
    if immutable_violations:
        reasons.append("immutable_violation")
    if non_actionable_changes:
        reasons.append("non_actionable_direct_change")
    if conditionally_incoherent:
        reasons.append("conditional_feature_without_upstream_support")

    acceptable = len(reasons) == 0
    return {
        "graph_id": graph["id"],
        "description": graph["description"],
        "acceptable": acceptable,
        "score": int(acceptable),
        "reasons": reasons,
        "immutable_violations": immutable_violations,
        "non_actionable_changes": non_actionable_changes,
        "conditionally_incoherent_features": conditionally_incoherent,
        "high_effort_cautions": high_effort_cautions,
    }


def summarize_graph_scores(recommendations: list[dict[str, Any]]) -> dict[str, Any]:
    if not recommendations:
        return {
            "recommendation_count": 0,
            "average_graph_robustness": 0.0,
            "fully_robust_recommendations": 0,
            "zero_robustness_recommendations": 0,
        }

    robustness_scores = [recommendation["graph_robustness"] for recommendation in recommendations]
    fully_robust = sum(1 for value in robustness_scores if value == 1.0)
    zero_robust = sum(1 for value in robustness_scores if value == 0.0)

    return {
        "recommendation_count": len(recommendations),
        "average_graph_robustness": round(sum(robustness_scores) / len(robustness_scores), 4),
        "fully_robust_recommendations": fully_robust,
        "zero_robustness_recommendations": zero_robust,
    }

