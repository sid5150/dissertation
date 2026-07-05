from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from credit_recourse.causal.scoring import score_recommendation_under_graph, summarize_graph_scores
from credit_recourse.paths import resolve_experiment_path
from credit_recourse.utils.io import write_json


def _load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run(recommendations_path: str | Path, graphs_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    recommendations_payload = _load_json(resolve_experiment_path(recommendations_path))
    graph_payload = _load_json(resolve_experiment_path(graphs_path))

    scored_recommendations = []
    for recommendation in recommendations_payload["recommendations"]:
        graph_scores = [
            score_recommendation_under_graph(recommendation, graph)
            for graph in graph_payload["graphs"]
        ]
        graph_robustness = sum(item["score"] for item in graph_scores) / len(graph_scores)

        enriched = dict(recommendation)
        enriched["graph_scores"] = graph_scores
        enriched["graph_robustness"] = graph_robustness
        scored_recommendations.append(enriched)

    output = {
        "dataset": recommendations_payload["dataset"],
        "model": recommendations_payload["model"],
        "method": recommendations_payload.get("method"),
        "sample_size": recommendations_payload.get("sample_size"),
        "dataset_split": recommendations_payload.get("dataset_split"),
        "model_params": recommendations_payload.get("model_params"),
        "allowed_actionability_categories": recommendations_payload.get("allowed_actionability_categories"),
        "graph_set": graph_payload["dataset"],
        "recommendations": scored_recommendations,
        "summary": summarize_graph_scores(scored_recommendations),
    }
    write_json(resolve_experiment_path(output_path), output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Score recommendation outputs under graph scenarios.")
    parser.add_argument("--recommendations", required=True, help="Path to recommendation JSON inside experiments/.")
    parser.add_argument("--graphs", required=True, help="Path to graph scenario JSON inside experiments/.")
    parser.add_argument("--output", required=True, help="Path for the scored output JSON inside experiments/.")
    args = parser.parse_args()

    output = run(args.recommendations, args.graphs, args.output)
    print(
        "Saved graph-scored outputs for "
        f"{output['dataset']} using method {output['method']}."
    )


if __name__ == "__main__":
    main()
