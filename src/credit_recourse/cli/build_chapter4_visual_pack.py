from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from credit_recourse.paths import PROJECT_ROOT, resolve_experiment_path

LOCAL_CACHE_DIR = (resolve_experiment_path("results") / ".cache").resolve()
LOCAL_MPL_DIR = (resolve_experiment_path("results") / ".mplconfig").resolve()
LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(LOCAL_CACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(LOCAL_MPL_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


def _load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_figure(fig: plt.Figure, path: str | Path) -> None:
    target = resolve_experiment_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _copy_to_dissertation(relative_source: str, relative_target: str) -> None:
    source = resolve_experiment_path(relative_source)
    target = PROJECT_ROOT / "dissertation" / relative_target
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())


def _dataset_summary_frame() -> pd.DataFrame:
    german = _load_json(resolve_experiment_path("results/metrics/german_credit_baseline_metrics.json"))
    heloc = _load_json(resolve_experiment_path("results/metrics/heloc_baseline_metrics.json"))

    rows = []
    for payload, role in [(german, "Primary structural analysis"), (heloc, "Secondary validation extension")]:
        dataset = payload["dataset"]
        class_distribution = dataset["target_distribution"]
        bad_count = int(class_distribution["0"])
        good_count = int(class_distribution["1"])
        feature_counts = payload["models"][0]["feature_counts"]
        rows.append(
            {
                "Dataset": dataset["name"].replace("_", " ").title(),
                "Role": role,
                "Rows": dataset["rows"],
                "Model Features": feature_counts["raw_total"],
                "Categorical": feature_counts["categorical"],
                "Numeric": feature_counts["numeric"],
                "Bad / Rejected Class": bad_count,
                "Good / Approved Class": good_count,
                "Good-Class Share": round(good_count / (good_count + bad_count), 3),
            }
        )
    return pd.DataFrame(rows)


def _write_dataset_summary_assets() -> None:
    frame = _dataset_summary_frame()
    csv_path = resolve_experiment_path("results/tables/chapter4_dataset_summary.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)

    colours = {"German Credit": "#3b82f6", "Heloc": "#f59e0b", "HELOC": "#f59e0b"}
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.0))

    datasets = frame["Dataset"].tolist()
    x = np.arange(len(datasets))

    row_values = frame["Rows"].to_numpy()
    axes[0].bar(x, row_values, color=[colours[d] for d in datasets], width=0.58)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["German\nCredit", "HELOC"])
    axes[0].set_title("Dataset size", fontsize=11)
    axes[0].set_ylabel("Rows")
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")
    for idx, value in enumerate(row_values):
        axes[0].text(idx, value + max(row_values) * 0.02, f"{int(value):,}", ha="center", va="bottom", fontsize=9)

    categorical = frame["Categorical"].to_numpy()
    numeric = frame["Numeric"].to_numpy()
    axes[1].bar(x, categorical, label="Categorical", color="#60a5fa", width=0.58)
    axes[1].bar(x, numeric, bottom=categorical, label="Numeric", color="#1d4ed8", width=0.58)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["German\nCredit", "HELOC"])
    axes[1].set_title("Feature composition", fontsize=11)
    axes[1].set_ylabel("Feature count")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")
    for idx, total in enumerate((categorical + numeric)):
        axes[1].text(idx, total + 0.35, f"{int(total)}", ha="center", va="bottom", fontsize=9)

    bad = frame["Bad / Rejected Class"].to_numpy()
    good = frame["Good / Approved Class"].to_numpy()
    axes[2].bar(x, bad, label="Bad / Rejected", color="#f87171", width=0.58)
    axes[2].bar(x, good, bottom=bad, label="Good / Approved", color="#34d399", width=0.58)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["German\nCredit", "HELOC"])
    axes[2].set_title("Class balance", fontsize=11)
    axes[2].set_ylabel("Cases")
    axes[2].legend(frameon=False, fontsize=8, loc="upper right")
    axes[2].grid(axis="y", alpha=0.25, linestyle="--")
    for idx, share in enumerate(frame["Good-Class Share"].to_numpy()):
        axes[2].text(idx, (bad[idx] + good[idx]) * 1.02, f"Good share: {share:.1%}", ha="center", va="bottom", fontsize=8.5)

    for ax in axes:
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    fig.suptitle("Dataset Scope, Feature Composition, and Class Balance", fontsize=13, y=1.03)
    fig.tight_layout()
    _save_figure(fig, "results/figures/chapter4_dataset_summary_table.png")


def _actionability_summary_frame() -> pd.DataFrame:
    paths = {
        "German Credit": resolve_experiment_path("configs/german_credit_actionability.csv"),
        "HELOC": resolve_experiment_path("configs/heloc_actionability.csv"),
    }
    rows: list[dict[str, Any]] = []
    for dataset, path in paths.items():
        frame = pd.read_csv(path)
        counts = frame["actionability_category"].value_counts().to_dict()
        for category in [
            "directly_actionable",
            "conditionally_actionable",
            "high_effort",
            "non_actionable_derived",
            "immutable",
        ]:
            rows.append(
                {
                    "Dataset": dataset,
                    "Category": category,
                    "Count": int(counts.get(category, 0)),
                }
            )
    return pd.DataFrame(rows)


def _write_actionability_assets() -> None:
    frame = _actionability_summary_frame()
    csv_path = resolve_experiment_path("results/tables/chapter4_actionability_category_summary.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)

    pivot = frame.pivot(index="Dataset", columns="Category", values="Count").fillna(0)
    category_order = [
        "directly_actionable",
        "conditionally_actionable",
        "high_effort",
        "non_actionable_derived",
        "immutable",
    ]
    labels = {
        "directly_actionable": "Direct",
        "conditionally_actionable": "Conditional",
        "high_effort": "High effort",
        "non_actionable_derived": "Non-actionable",
        "immutable": "Immutable",
    }
    colors = {
        "directly_actionable": "#2a9d8f",
        "conditionally_actionable": "#e9c46a",
        "high_effort": "#f4a261",
        "non_actionable_derived": "#577590",
        "immutable": "#b56576",
    }

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(pivot.index))
    width = 0.14
    offsets = np.linspace(-2 * width, 2 * width, len(category_order))

    for offset, category in zip(offsets, category_order):
        values = pivot[category].to_numpy()
        bars = ax.bar(x + offset, values, width=width, color=colors[category], label=labels[category])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.15, str(int(value)), ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index)
    ax.set_ylabel("Feature count")
    ax.set_title("Actionability Category Distribution by Dataset")
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.set_ylim(0, max(pivot.max()) + 2)
    _save_figure(fig, "results/figures/chapter4_actionability_distribution.png")


def _draw_box(ax: plt.Axes, xy: tuple[float, float], width: float, height: float, text: str, color: str) -> None:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.2,
        edgecolor="#1f2937",
        facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=9.5, wrap=True)


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    arrow = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, linewidth=1.2, color="#334155")
    ax.add_patch(arrow)


def _write_workflow_figure() -> None:
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _draw_box(ax, (0.03, 0.58), 0.16, 0.18, "Public credit data\nGerman Credit\nand HELOC", "#dbeafe")
    _draw_box(ax, (0.23, 0.58), 0.16, 0.18, "Preprocessing and\nreporting-space\nmapping", "#e0f2fe")
    _draw_box(ax, (0.43, 0.58), 0.16, 0.18, "Predictive models\nLogistic Regression\nand Random Forest", "#dcfce7")
    _draw_box(ax, (0.63, 0.58), 0.16, 0.18, "Recourse generation\nBaseline and\nactionable comparator", "#fef3c7")
    _draw_box(ax, (0.83, 0.58), 0.14, 0.18, "Layered evaluation\nValidity through\ngraph robustness", "#fee2e2")

    _draw_box(ax, (0.25, 0.18), 0.18, 0.16, "Actionability map\nImmutable, direct,\nconditional, high-effort", "#f5f3ff")
    _draw_box(ax, (0.57, 0.18), 0.18, 0.16, "Graph scenarios\nThree plausible credit DAGs", "#ede9fe")
    _draw_box(ax, (0.80, 0.18), 0.15, 0.16, "Outputs\nTables, figures,\ncase studies", "#ecfccb")

    _arrow(ax, (0.19, 0.72), (0.23, 0.72))
    _arrow(ax, (0.39, 0.72), (0.43, 0.72))
    _arrow(ax, (0.59, 0.72), (0.63, 0.72))
    _arrow(ax, (0.79, 0.72), (0.83, 0.72))
    _arrow(ax, (0.34, 0.34), (0.34, 0.58))
    _arrow(ax, (0.66, 0.34), (0.66, 0.58))
    _arrow(ax, (0.90, 0.58), (0.88, 0.34))

    ax.text(0.5, 0.92, "Chapter 4 Experimental Workflow", ha="center", va="center", fontsize=14, weight="bold")
    ax.text(
        0.5,
        0.08,
        "The setup separates modelling, actionability interpretation, and graph-wise evaluation so that recourse quality is not judged by decision flipping alone.",
        ha="center",
        va="center",
        fontsize=9,
        color="#374151",
    )
    _save_figure(fig, "results/figures/chapter4_experimental_workflow.png")


def _draw_graph(ax: plt.Axes, title: str, subtitle: str, edges: list[list[str]]) -> None:
    positions = {
        "age": (0.12, 0.78),
        "personal_status": (0.12, 0.24),
        "employment_since": (0.39, 0.51),
        "savings_status": (0.66, 0.78),
        "credit_amount": (0.66, 0.24),
        "installment_rate": (0.88, 0.51),
    }
    colors = {
        "age": "#cbd5e1",
        "personal_status": "#cbd5e1",
        "employment_since": "#bfdbfe",
        "savings_status": "#bbf7d0",
        "credit_amount": "#fde68a",
        "installment_rate": "#fecaca",
    }
    label_map = {
        "age": "Age",
        "personal_status": "Personal\nstatus",
        "employment_since": "Employment\nsince",
        "savings_status": "Savings\nstatus",
        "credit_amount": "Credit\namount",
        "installment_rate": "Installment\nrate",
    }

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    panel = FancyBboxPatch(
        (0.015, 0.02),
        0.97,
        0.90,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.4,
        edgecolor="#cbd5e1",
        facecolor="white",
        transform=ax.transAxes,
        zorder=0,
    )
    ax.add_patch(panel)

    for source, target in edges:
        _arrow(ax, positions[source], positions[target])

    for node, (x, y) in positions.items():
        patch = FancyBboxPatch(
            (x - 0.085, y - 0.075),
            0.17,
            0.15,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            linewidth=1.2,
            edgecolor="#334155",
            facecolor=colors[node],
        )
        ax.add_patch(patch)
        ax.text(x, y, label_map[node], ha="center", va="center", fontsize=10.5, weight="medium")

    ax.text(0.5, 1.03, title, ha="center", va="bottom", fontsize=13.5, weight="bold", transform=ax.transAxes)
    ax.text(0.5, -0.08, subtitle, ha="center", va="top", fontsize=10.0, color="#475569", transform=ax.transAxes, wrap=True)


def _write_graph_scenario_figure() -> None:
    payload = _load_json(resolve_experiment_path("configs/german_credit_graph_scenarios.json"))
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 13.0))
    subtitles = {
        "graph_1_baseline_capacity": "Default structure for trustworthy recourse evaluation.",
        "graph_2_savings_mediation": "Savings is treated as a stronger mediating pathway.",
        "graph_3_parallel_indicators": "Burden and amount are treated as parallel descendants of economic capacity.",
    }
    for ax, graph in zip(axes, payload["graphs"]):
        title = graph["id"].replace("graph_", "Graph ").replace("_", " ").title()
        _draw_graph(ax, title, subtitles[graph["id"]], graph["edges"])
    fig.subplots_adjust(top=0.93, bottom=0.04, hspace=0.33)
    fig.suptitle("German Credit Graph-Uncertainty Scenarios", fontsize=18, y=0.985, weight="bold")
    _save_figure(fig, "results/figures/chapter4_graph_scenarios.png")


def _write_recourse_configuration_table() -> None:
    frame = pd.DataFrame(
        [
            {
                "Dataset": "German Credit",
                "Model": "Random Forest",
                "Recourse Method": "Nearest-positive baseline",
                "Evaluation Scope": "Full negatively predicted test set",
                "Stored Output": "Recommendation JSON + graph-scored JSON",
            },
            {
                "Dataset": "German Credit",
                "Model": "Random Forest",
                "Recourse Method": "Actionability-aware plausible-neighbor",
                "Evaluation Scope": "Full negatively predicted test set",
                "Stored Output": "Recommendation JSON + graph-scored JSON",
            },
            {
                "Dataset": "German Credit",
                "Model": "Logistic Regression",
                "Recourse Method": "Nearest-positive baseline",
                "Evaluation Scope": "Full negatively predicted test set",
                "Stored Output": "Recommendation JSON + graph-scored JSON",
            },
            {
                "Dataset": "German Credit",
                "Model": "Logistic Regression",
                "Recourse Method": "Actionability-aware plausible-neighbor",
                "Evaluation Scope": "Full negatively predicted test set",
                "Stored Output": "Recommendation JSON + graph-scored JSON",
            },
            {
                "Dataset": "HELOC",
                "Model": "Random Forest",
                "Recourse Method": "Nearest-positive baseline",
                "Evaluation Scope": "Full negatively predicted test set",
                "Stored Output": "Recommendation JSON + graph-scored JSON",
            },
            {
                "Dataset": "HELOC",
                "Model": "Random Forest",
                "Recourse Method": "Actionability-aware plausible-neighbor",
                "Evaluation Scope": "Full negatively predicted test set",
                "Stored Output": "Recommendation JSON + graph-scored JSON",
            },
        ]
    )
    csv_path = resolve_experiment_path("results/tables/chapter4_recourse_configuration.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)


def _write_evaluation_layers_figure() -> None:
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    layers = [
        ("1. Validity", "Prediction\nflips", "#dbeafe", 0.06),
        ("2. Sparsity and cost", "Few changes\nreasonable effort", "#dcfce7", 0.24),
        ("3. Plausibility", "Close to observed\npositive cases", "#fef3c7", 0.42),
        ("4. Actionability", "Respects feature\nchange rules", "#fee2e2", 0.60),
        ("5. Graph robustness", "Acceptable across\nplausible graphs", "#ede9fe", 0.78),
    ]

    for title, body, color, x in layers:
        _draw_box(ax, (x, 0.30), 0.16, 0.38, f"{title}\n\n{body}", color)
    for index in range(len(layers) - 1):
        _arrow(ax, (layers[index][3] + 0.16, 0.49), (layers[index + 1][3], 0.49))

    ax.text(0.5, 0.88, "Layered Recourse Evaluation Protocol", ha="center", va="center", fontsize=14, weight="bold")
    ax.text(
        0.5,
        0.12,
        "A recommendation is only treated as trustworthy if it survives every layer rather than merely crossing the classifier boundary.",
        ha="center",
        va="center",
        fontsize=9,
        color="#374151",
    )
    _save_figure(fig, "results/figures/chapter4_evaluation_layers.png")


def main() -> None:
    _write_dataset_summary_assets()
    _write_actionability_assets()
    _write_workflow_figure()
    _write_graph_scenario_figure()
    _write_recourse_configuration_table()
    _write_evaluation_layers_figure()

    _copy_to_dissertation("results/figures/chapter4_dataset_summary_table.png", "figures/chapter_04_dataset_summary_table.png")
    _copy_to_dissertation("results/figures/chapter4_actionability_distribution.png", "figures/chapter_04_actionability_distribution.png")
    _copy_to_dissertation("results/figures/chapter4_experimental_workflow.png", "figures/chapter_04_experimental_workflow.png")
    _copy_to_dissertation("results/figures/chapter4_graph_scenarios.png", "figures/chapter_04_graph_scenarios.png")
    _copy_to_dissertation("results/figures/chapter4_evaluation_layers.png", "figures/chapter_04_evaluation_layers.png")
    _copy_to_dissertation("results/tables/chapter4_dataset_summary.csv", "tables/chapter_04_dataset_summary.csv")
    _copy_to_dissertation("results/tables/chapter4_actionability_category_summary.csv", "tables/chapter_04_actionability_category_summary.csv")
    _copy_to_dissertation("results/tables/chapter4_recourse_configuration.csv", "tables/chapter_04_recourse_configuration.csv")


if __name__ == "__main__":
    main()
