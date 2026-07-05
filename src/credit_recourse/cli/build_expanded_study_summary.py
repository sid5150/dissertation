from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from credit_recourse.paths import resolve_experiment_path

LOCAL_CACHE_DIR = (resolve_experiment_path("results") / ".cache").resolve()
LOCAL_MPL_DIR = (resolve_experiment_path("results") / ".mplconfig").resolve()
LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(LOCAL_CACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(LOCAL_MPL_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _frame_to_markdown(frame: pd.DataFrame) -> str:
    columns = frame.columns.tolist()
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for _, row in frame.iterrows():
        formatted = []
        for value in row.tolist():
            if isinstance(value, float):
                formatted.append(f"{value:.3f}")
            else:
                formatted.append(str(value))
        rows.append("| " + " | ".join(formatted) + " |")
    return "\n".join([header, separator, *rows])


def _build_row(payload: dict[str, Any], dataset_scope: str) -> dict[str, Any]:
    recs = payload["recommendations"]
    avg_changes = sum(item["num_changed_features"] for item in recs) / len(recs)
    immutable_cases = sum(1 for item in recs if item.get("immutable_violations"))
    return {
        "dataset_scope": dataset_scope,
        "dataset": payload["dataset"],
        "model": payload["model"],
        "method": payload["method"],
        "recommendations": len(recs),
        "average_changed_features": round(avg_changes, 3),
        "average_graph_robustness": payload["summary"]["average_graph_robustness"],
        "fully_robust_recommendations": payload["summary"]["fully_robust_recommendations"],
        "zero_robustness_recommendations": payload["summary"]["zero_robustness_recommendations"],
        "recommendations_with_immutable_violations": immutable_cases,
    }


def _build_figure(frame: pd.DataFrame, output_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    subset = frame.copy()
    dataset_short = {
        "german_credit": "German",
        "heloc": "HELOC",
    }
    model_short = {
        "random_forest": "RF",
        "logistic_regression": "LR",
    }
    method_short = {
        "nearest_positive_baseline": "Baseline",
        "actionability_aware_plausible_neighbor": "Actionable",
    }
    subset["label"] = subset.apply(
        lambda row: f"{dataset_short.get(row['dataset'], row['dataset'])}\n"
        f"{model_short.get(row['model'], row['model'])}\n"
        f"{method_short.get(row['method'], row['method'])}",
        axis=1,
    )

    colors = ["#9c6644" if "nearest" in method else "#2a9d8f" for method in subset["method"]]

    axes[0].bar(subset["label"], subset["average_graph_robustness"], color=colors, width=0.65)
    axes[0].set_ylabel("Average Graph Robustness")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Expanded Study: Graph Robustness")
    axes[0].tick_params(axis="x", rotation=0, labelsize=9)
    for idx, value in enumerate(subset["average_graph_robustness"]):
        axes[0].text(idx, value + 0.02, f"{value:.2f}", ha="center", va="bottom", fontsize=9)

    axes[1].bar(subset["label"], subset["average_changed_features"], color=colors, width=0.65)
    axes[1].set_ylabel("Average Changed Features")
    axes[1].set_title("Expanded Study: Recommendation Size")
    axes[1].tick_params(axis="x", rotation=0, labelsize=9)
    for idx, value in enumerate(subset["average_changed_features"]):
        axes[1].text(idx, value + 0.15, f"{value:.2f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Expanded Trustworthy Recourse Evidence Base", fontsize=13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run(output_csv: str, output_md: str, output_png: str) -> None:
    payload_specs = [
        ("German Credit full", "results/case_studies/german_credit_rf_nearest_positive_graph_scored_full.json"),
        ("German Credit full", "results/case_studies/german_credit_rf_actionable_neighbor_graph_scored_full.json"),
        ("German Credit full", "results/case_studies/german_credit_lr_nearest_positive_graph_scored_full.json"),
        ("German Credit full", "results/case_studies/german_credit_lr_actionable_neighbor_graph_scored_full.json"),
        ("HELOC full", "results/case_studies/heloc_rf_nearest_positive_graph_scored_full.json"),
        ("HELOC full", "results/case_studies/heloc_rf_actionable_neighbor_graph_scored_full.json"),
    ]

    rows = []
    for scope, path in payload_specs:
        payload = _load_json(resolve_experiment_path(path))
        rows.append(_build_row(payload, scope))

    frame = pd.DataFrame(rows)
    csv_path = resolve_experiment_path(output_csv)
    md_path = resolve_experiment_path(output_md)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    md_path.write_text(_frame_to_markdown(frame), encoding="utf-8")

    _build_figure(frame, resolve_experiment_path(output_png))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an expanded study summary table and figure.")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--output-png", required=True)
    args = parser.parse_args()

    run(args.output_csv, args.output_md, args.output_png)
    print("Saved expanded study summary artifacts.")


if __name__ == "__main__":
    main()
