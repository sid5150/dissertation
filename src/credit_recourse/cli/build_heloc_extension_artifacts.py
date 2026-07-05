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


def _scenario_acceptance(payload: dict[str, Any]) -> dict[str, float]:
    recommendations = payload["recommendations"]
    acceptance = {}
    for index, _graph in enumerate(recommendations[0]["graph_scores"]):
        name = f"graph_{index + 1}"
        accepted = sum(1 for rec in recommendations if rec["graph_scores"][index]["acceptable"])
        acceptance[name] = accepted / len(recommendations)
    return acceptance


def _actionability_mix(payload: dict[str, Any]) -> dict[str, float]:
    counts: dict[str, int] = {}
    total = 0
    for rec in payload["recommendations"]:
        for change in rec.get("changed_features", []):
            category = change.get("actionability_category", "unknown")
            counts[category] = counts.get(category, 0) + 1
            total += 1
    if total == 0:
        return {}
    return {key: value / total for key, value in counts.items()}


def _summary_row(payload: dict[str, Any], label: str, variant_group: str) -> dict[str, Any]:
    recommendations = payload["recommendations"]
    scenario_acceptance = _scenario_acceptance(payload)
    actionability_mix = _actionability_mix(payload)
    not_flipped = sum(1 for rec in recommendations if rec["predicted_outcome_after"] != 1)
    fully_robust = sum(1 for rec in recommendations if rec["graph_robustness"] == 1)
    zero_robust = sum(1 for rec in recommendations if rec["graph_robustness"] == 0)
    return {
        "label": label,
        "variant_group": variant_group,
        "dataset_split_seed": payload.get("dataset_split", {}).get("random_state"),
        "recommendations": len(recommendations),
        "flip_rate": sum(1 for rec in recommendations if rec["predicted_outcome_after"] == 1) / len(recommendations),
        "average_changed_features": sum(rec["num_changed_features"] for rec in recommendations) / len(recommendations),
        "median_changed_features": float(pd.Series([rec["num_changed_features"] for rec in recommendations]).median()),
        "average_graph_robustness": payload["summary"]["average_graph_robustness"],
        "fully_robust_recommendations": fully_robust,
        "zero_robustness_recommendations": zero_robust,
        "not_flipped_recommendations": not_flipped,
        "scenario_1_acceptance": scenario_acceptance.get("graph_1", np.nan),
        "scenario_2_acceptance": scenario_acceptance.get("graph_2", np.nan),
        "scenario_3_acceptance": scenario_acceptance.get("graph_3", np.nan),
        "directly_actionable_share": actionability_mix.get("directly_actionable", 0.0),
        "conditionally_actionable_share": actionability_mix.get("conditionally_actionable", 0.0),
        "high_effort_share": actionability_mix.get("high_effort", 0.0),
        "non_actionable_share": actionability_mix.get("non_actionable_derived", 0.0),
    }


def _build_method_comparison_frame() -> pd.DataFrame:
    specs = [
        ("HELOC RF Baseline", "main", "results/case_studies/heloc_rf_nearest_positive_graph_scored_full.json"),
        ("HELOC RF Actionable", "main", "results/case_studies/heloc_rf_actionable_neighbor_graph_scored_full.json"),
        (
            "HELOC RF Actionable (Direct-only ablation)",
            "ablation",
            "results/case_studies/heloc_rf_actionable_neighbor_graph_scored_full_direct_only.json",
        ),
    ]
    rows = []
    for label, variant_group, path in specs:
        rows.append(_summary_row(_load_json(resolve_experiment_path(path)), label, variant_group))
    return pd.DataFrame(rows)


def _build_seed_frame() -> pd.DataFrame:
    specs = [
        ("Seed 7", "results/case_studies/heloc_rf_actionable_neighbor_graph_scored_seedpanel_seed07.json"),
        ("Seed 42", "results/case_studies/heloc_rf_actionable_neighbor_graph_scored_seedpanel_seed42.json"),
        ("Seed 99", "results/case_studies/heloc_rf_actionable_neighbor_graph_scored_seedpanel_seed99.json"),
    ]
    rows = []
    for label, path in specs:
        rows.append(_summary_row(_load_json(resolve_experiment_path(path)), label, "seed"))
    frame = pd.DataFrame(rows)
    return frame.sort_values("dataset_split_seed").reset_index(drop=True)


def _build_method_comparison_figure(frame: pd.DataFrame, output_path: str) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    display = frame.copy()
    display["short_label"] = [
        "Baseline",
        "Actionable",
        "Direct-only\nablation",
    ]

    metrics = [
        ("flip_rate", "Flip Rate", 1.05),
        ("average_graph_robustness", "Avg Graph Robustness", 1.05),
        ("average_changed_features", "Avg Changed Features", None),
    ]
    colors = ["#9c6644", "#2a9d8f", "#457b9d"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    x = np.arange(len(display))

    for ax, (column, title, upper), color in zip(axes, metrics, colors):
        bars = ax.bar(x, display[column], color=color, width=0.62)
        ax.set_xticks(x)
        ax.set_xticklabels(display["short_label"])
        ax.set_title(title)
        if upper is not None:
            ax.set_ylim(0, upper)
        for bar, value in zip(bars, display[column]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.02 if upper else max(display[column]) * 0.02),
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle("HELOC Full-Branch Comparison and Actionability Ablation", fontsize=12.5)
    _save_figure(fig, output_path)


def _build_seed_figure(frame: pd.DataFrame, output_path: str) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax1 = plt.subplots(figsize=(10.5, 4.6), constrained_layout=True)

    x = np.arange(len(frame))
    bars = ax1.bar(x, frame["average_changed_features"], color="#d4a373", width=0.5, label="Avg changed features")
    ax1.set_ylabel("Average Changed Features", color="#6b4f3a")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Seed {seed}" for seed in frame["dataset_split_seed"]])
    for bar, value in zip(bars, frame["average_changed_features"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, value + 0.08, f"{value:.2f}", ha="center", va="bottom", fontsize=9)

    ax2 = ax1.twinx()
    ax2.plot(x, frame["flip_rate"], marker="o", linewidth=2.0, color="#2a9d8f", label="Flip rate")
    ax2.plot(x, frame["average_graph_robustness"], marker="s", linewidth=2.0, color="#264653", label="Avg graph robustness")
    ax2.set_ylabel("Rate / Robustness", color="#264653")
    ax2.set_ylim(0, 1.05)
    for idx, value in enumerate(frame["flip_rate"]):
        ax2.text(idx, value + 0.03, f"{value:.2f}", ha="center", va="bottom", fontsize=9, color="#2a9d8f")
    for idx, value in enumerate(frame["average_graph_robustness"]):
        ax2.text(idx, value - 0.08, f"{value:.2f}", ha="center", va="bottom", fontsize=9, color="#264653")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(handles1 + handles2, labels1 + labels2, frameon=False, loc="upper center", ncols=3)
    fig.suptitle("HELOC Retraining-Seed Robustness for the Actionable Comparator", fontsize=12.5)
    _save_figure(fig, output_path)


def run(output_method_csv: str, output_seed_csv: str, output_method_png: str, output_seed_png: str) -> None:
    method_frame = _build_method_comparison_frame()
    seed_frame = _build_seed_frame()

    method_csv = resolve_experiment_path(output_method_csv)
    seed_csv = resolve_experiment_path(output_seed_csv)
    method_csv.parent.mkdir(parents=True, exist_ok=True)
    method_frame.to_csv(method_csv, index=False)
    seed_frame.to_csv(seed_csv, index=False)

    _build_method_comparison_figure(method_frame, output_method_png)
    _build_seed_figure(seed_frame, output_seed_png)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HELOC extension summary tables and figures.")
    parser.add_argument("--output-method-csv", required=True)
    parser.add_argument("--output-seed-csv", required=True)
    parser.add_argument("--output-method-png", required=True)
    parser.add_argument("--output-seed-png", required=True)
    args = parser.parse_args()

    run(
        output_method_csv=args.output_method_csv,
        output_seed_csv=args.output_seed_csv,
        output_method_png=args.output_method_png,
        output_seed_png=args.output_seed_png,
    )
    print("Saved HELOC extension artifacts.")


if __name__ == "__main__":
    main()
