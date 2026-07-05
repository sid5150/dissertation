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
import numpy as np


def _load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_figure(fig: plt.Figure, path: str | Path) -> None:
    target = resolve_experiment_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _run_label(row: pd.Series) -> str:
    dataset_short = {"german_credit": "German", "heloc": "HELOC"}
    model_short = {"random_forest": "RF", "logistic_regression": "LR"}
    method_short = {
        "nearest_positive_baseline": "Baseline",
        "actionability_aware_plausible_neighbor": "Actionable",
    }
    return (
        f"{dataset_short.get(row['dataset'], row['dataset'])}\n"
        f"{model_short.get(row['model'], row['model'])}\n"
        f"{method_short.get(row['method'], row['method'])}"
    )


def _expanded_summary_frame() -> pd.DataFrame:
    return pd.read_csv(resolve_experiment_path("results/tables/expanded_study_summary.csv"))


def _build_summary_table_figure(output_path: str) -> None:
    frame = _expanded_summary_frame().copy()
    frame["label"] = frame.apply(
        lambda row: (
            f"{'German' if row['dataset']=='german_credit' else 'HELOC'} "
            f"{'RF' if row['model']=='random_forest' else 'LR'} "
            f"{'Baseline' if row['method']=='nearest_positive_baseline' else 'Actionable'}"
        ),
        axis=1,
    )
    display = frame[
        [
            "label",
            "recommendations",
            "average_changed_features",
            "average_graph_robustness",
            "fully_robust_recommendations",
            "zero_robustness_recommendations",
        ]
    ].copy()
    display.columns = ["Run", "N", "Avg Changed", "Avg Robust", "Fully Robust", "Zero Robust"]
    display["N"] = display["N"].map(lambda value: f"{int(value):,}")
    display["Avg Changed"] = display["Avg Changed"].map(lambda value: f"{value:.3f}".rstrip("0").rstrip("."))
    display["Avg Robust"] = display["Avg Robust"].map(lambda value: f"{value:.3f}".rstrip("0").rstrip("."))
    display["Fully Robust"] = display["Fully Robust"].map(lambda value: f"{int(value):,}")
    display["Zero Robust"] = display["Zero Robust"].map(lambda value: f"{int(value):,}")

    fig, ax = plt.subplots(figsize=(13.2, 4.8))
    ax.axis("off")
    table = ax.table(
        cellText=display.values,
        colLabels=display.columns,
        loc="center",
        cellLoc="center",
        colWidths=[0.28, 0.08, 0.14, 0.14, 0.16, 0.16],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.9)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold", color="black")
            cell.set_facecolor("#dcefe9")
            cell.set_height(0.10)
        else:
            cell.set_height(0.09)
            if row % 2 == 0:
                cell.set_facecolor("#f8f8f8")
            if col == 0:
                cell.set_text_props(ha="left")

    ax.set_title("Expanded Study Summary Table", fontsize=13, pad=8)
    _save_figure(fig, output_path)


def _build_model_performance_figure(output_path: str) -> None:
    german = _load_json(resolve_experiment_path("results/metrics/german_credit_baseline_metrics.json"))
    heloc = _load_json(resolve_experiment_path("results/metrics/heloc_baseline_metrics.json"))

    def to_frame(payload: dict[str, Any], dataset_label: str) -> pd.DataFrame:
        rows = []
        for model in payload["models"]:
            metrics = model["metrics"]
            rows.append(
                {
                    "dataset": dataset_label,
                    "model": model["model_name"],
                    "accuracy": metrics["accuracy"],
                    "f1": metrics["f1"],
                    "roc_auc": metrics["roc_auc"],
                }
            )
        return pd.DataFrame(rows)

    frame = pd.concat(
        [
            to_frame(german, "German Credit"),
            to_frame(heloc, "HELOC"),
        ],
        ignore_index=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    metrics = ["accuracy", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "F1", "ROC-AUC"]
    colors = ["#457b9d", "#e76f51"]

    for ax, dataset in zip(axes, ["German Credit", "HELOC"]):
        subset = frame.loc[frame["dataset"] == dataset].reset_index(drop=True)
        x = np.arange(len(metrics))
        width = 0.34
        for idx, (_, row) in enumerate(subset.iterrows()):
            values = [row[m] for m in metrics]
            offset = (-width / 2) if idx == 0 else (width / 2)
            ax.bar(x + offset, values, width=width, color=colors[idx], label=row["model"].replace("_", " ").title())
            for j, value in enumerate(values):
                ax.text(x[j] + offset, value + 0.01, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels)
        ax.set_ylim(0, 1.05)
        ax.set_title(dataset)
        ax.set_ylabel("Score")
        ax.legend(frameon=False)

    fig.suptitle("Baseline Predictive Model Performance", fontsize=13)
    _save_figure(fig, output_path)


def _recommendation_level_reason_counts(payload: dict[str, Any]) -> dict[str, int]:
    tracked = [
        "immutable_violation",
        "non_actionable_direct_change",
        "conditional_feature_without_upstream_support",
        "prediction_not_flipped",
    ]
    counts = {key: 0 for key in tracked}
    for recommendation in payload["recommendations"]:
        reasons = set()
        for graph_score in recommendation.get("graph_scores", []):
            reasons.update(graph_score.get("reasons", []))
        for key in tracked:
            if key in reasons:
                counts[key] += 1
    return counts


def _build_failure_reason_figure(output_path: str) -> None:
    payload_specs = [
        ("German RF\nBaseline", "results/case_studies/german_credit_rf_nearest_positive_graph_scored_full.json"),
        ("German RF\nActionable", "results/case_studies/german_credit_rf_actionable_neighbor_graph_scored_full.json"),
        ("German LR\nBaseline", "results/case_studies/german_credit_lr_nearest_positive_graph_scored_full.json"),
        ("German LR\nActionable", "results/case_studies/german_credit_lr_actionable_neighbor_graph_scored_full.json"),
        ("HELOC RF\nBaseline", "results/case_studies/heloc_rf_nearest_positive_graph_scored_full.json"),
        ("HELOC RF\nActionable", "results/case_studies/heloc_rf_actionable_neighbor_graph_scored_full.json"),
    ]

    rows = []
    for label, path in payload_specs:
        payload = _load_json(resolve_experiment_path(path))
        counts = _recommendation_level_reason_counts(payload)
        counts["label"] = label
        counts["n"] = len(payload["recommendations"])
        rows.append(counts)
    frame = pd.DataFrame(rows)

    reason_order = [
        "immutable_violation",
        "non_actionable_direct_change",
        "conditional_feature_without_upstream_support",
        "prediction_not_flipped",
    ]
    reason_labels = {
        "immutable_violation": "Immutable",
        "non_actionable_direct_change": "Non-actionable",
        "conditional_feature_without_upstream_support": "No upstream support",
        "prediction_not_flipped": "No flip",
    }
    colors = {
        "immutable_violation": "#8d99ae",
        "non_actionable_direct_change": "#e76f51",
        "conditional_feature_without_upstream_support": "#f4a261",
        "prediction_not_flipped": "#6d597a",
    }

    proportion_frame = frame.copy()
    for reason in reason_order:
        proportion_frame[reason] = proportion_frame[reason] / proportion_frame["n"]

    matrix = proportion_frame[reason_order].to_numpy()
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    im = ax.imshow(matrix, cmap="OrRd", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(reason_order)))
    ax.set_xticklabels([reason_labels[reason] for reason in reason_order], rotation=12, ha="right")
    ax.set_yticks(np.arange(len(proportion_frame)))
    ax.set_yticklabels(proportion_frame["label"])
    ax.set_title("Failure Reason Prevalence by Run", fontsize=11.5, pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Proportion of Recommendations Affected")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="black" if value < 0.6 else "white",
                fontsize=9,
            )
    _save_figure(fig, output_path)


def _build_case_study_figure(output_path: str) -> None:
    baseline = _load_json(resolve_experiment_path("results/case_studies/german_credit_nearest_positive_graph_scored.json"))
    stronger = _load_json(resolve_experiment_path("results/case_studies/german_credit_actionable_neighbor_graph_scored.json"))
    selected_cases = [374, 814, 321, 735]
    baseline_map = {item["case_index"]: item for item in baseline["recommendations"]}
    stronger_map = {item["case_index"]: item for item in stronger["recommendations"]}

    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.4), constrained_layout=True)
    x = np.arange(len(selected_cases))
    width = 0.34

    baseline_changes = [baseline_map[idx]["num_changed_features"] for idx in selected_cases]
    stronger_changes = [stronger_map[idx]["num_changed_features"] for idx in selected_cases]
    axes[0].bar(x - width / 2, baseline_changes, width=width, color="#9c6644", label="Baseline")
    axes[0].bar(x + width / 2, stronger_changes, width=width, color="#2a9d8f", label="Actionable")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(idx) for idx in selected_cases])
    axes[0].set_title("Changed Features by Case")
    axes[0].set_ylabel("Number of Changed Features")
    axes[0].legend(frameon=False)
    for idx, value in enumerate(baseline_changes):
        axes[0].text(x[idx] - width / 2, value + 0.2, str(value), ha="center", va="bottom", fontsize=9)
    for idx, value in enumerate(stronger_changes):
        axes[0].text(x[idx] + width / 2, value + 0.2, str(value), ha="center", va="bottom", fontsize=9)

    baseline_robustness = [baseline_map[idx]["graph_robustness"] for idx in selected_cases]
    stronger_robustness = [stronger_map[idx]["graph_robustness"] for idx in selected_cases]
    axes[1].bar(x - width / 2, baseline_robustness, width=width, color="#9c6644", label="Baseline")
    axes[1].bar(x + width / 2, stronger_robustness, width=width, color="#2a9d8f", label="Actionable")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(idx) for idx in selected_cases])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Graph Robustness by Case")
    axes[1].set_ylabel("Graph Robustness")
    for idx, value in enumerate(baseline_robustness):
        axes[1].text(x[idx] - width / 2, value + 0.03, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    for idx, value in enumerate(stronger_robustness):
        axes[1].text(x[idx] + width / 2, value + 0.03, f"{value:.2f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Selected German Credit Case Study Comparisons", fontsize=11.5)
    _save_figure(fig, output_path)


def run() -> None:
    _build_summary_table_figure("results/figures/chapter5_expanded_summary_table.png")
    _build_model_performance_figure("results/figures/chapter5_model_performance_comparison.png")
    _build_failure_reason_figure("results/figures/chapter5_failure_reason_breakdown.png")
    _build_case_study_figure("results/figures/chapter5_case_study_comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Chapter 5 visual pack.")
    parser.parse_args()
    run()
    print("Saved Chapter 5 visual pack.")


if __name__ == "__main__":
    main()
