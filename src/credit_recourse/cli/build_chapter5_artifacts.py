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
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(LOCAL_MPL_DIR),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _recommendation_failure_reasons(recommendation: dict[str, Any]) -> list[str]:
    reasons = set()
    for graph_score in recommendation.get("graph_scores", []):
        for reason in graph_score.get("reasons", []):
            reasons.add(reason)
    return sorted(reasons)


def _build_method_summary(label: str, payload: dict[str, Any]) -> dict[str, Any]:
    recommendations = payload["recommendations"]
    recommendation_count = len(recommendations)
    average_changed_features = sum(item["num_changed_features"] for item in recommendations) / recommendation_count
    immutable_violations = sum(1 for item in recommendations if item.get("immutable_violations"))
    summary = payload["summary"]

    return {
        "method": label,
        "recommendations": recommendation_count,
        "average_changed_features": round(average_changed_features, 2),
        "average_graph_robustness": summary["average_graph_robustness"],
        "fully_robust_recommendations": summary["fully_robust_recommendations"],
        "zero_robustness_recommendations": summary["zero_robustness_recommendations"],
        "recommendations_with_immutable_violations": immutable_violations,
    }


def _frame_to_markdown(frame: pd.DataFrame) -> str:
    columns = frame.columns.tolist()
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for _, row in frame.iterrows():
        formatted = []
        for value in row.tolist():
            if isinstance(value, float):
                formatted.append(f"{value:.2f}")
            else:
                formatted.append(str(value))
        rows.append("| " + " | ".join(formatted) + " |")
    return "\n".join([header, separator, *rows])


def _case_study_markdown(
    baseline_payload: dict[str, Any],
    stronger_payload: dict[str, Any],
    selected_case_indices: list[int],
) -> str:
    baseline_map = {item["case_index"]: item for item in baseline_payload["recommendations"]}
    stronger_map = {item["case_index"]: item for item in stronger_payload["recommendations"]}

    lines = [
        "# Selected Case Studies",
        "",
        "These case studies compare the nearest-positive baseline with the actionability-aware plausible-neighbor comparator on the same negatively predicted German Credit instances.",
        "",
    ]

    for case_index in selected_case_indices:
        baseline = baseline_map[case_index]
        stronger = stronger_map[case_index]
        lines.extend(
            [
                f"## Case {case_index}",
                "",
                "| Method | Changed Features | Graph Robustness | Key Failure Reasons |",
                "|---|---:|---:|---|",
                f"| Nearest-positive baseline | {baseline['num_changed_features']} | {baseline['graph_robustness']:.2f} | {', '.join(_recommendation_failure_reasons(baseline)) or 'None'} |",
                f"| Actionability-aware plausible-neighbor | {stronger['num_changed_features']} | {stronger['graph_robustness']:.2f} | {', '.join(_recommendation_failure_reasons(stronger)) or 'None'} |",
                "",
                "Baseline changed features:",
                f"`{', '.join(feature['feature'] for feature in baseline['changed_features'])}`",
                "",
                "Stronger comparator changed features:",
                f"`{', '.join(feature['feature'] for feature in stronger['changed_features'])}`",
                "",
            ]
        )

        if stronger["graph_robustness"] < 1.0:
            lines.extend(
                [
                    "Interpretation:",
                    "This case remains graph-sensitive even under the stronger comparator, which is useful because it shows that actionability-aware generation reduces but does not completely eliminate structural risk.",
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    "Interpretation:",
                    "This case illustrates the main dissertation result: a naive baseline copies many weakly actionable changes, while the stronger comparator finds a much smaller and graph-robust intervention set.",
                    "",
                ]
            )

    return "\n".join(lines)


def _build_graph_robustness_figure(
    baseline_payload: dict[str, Any],
    stronger_payload: dict[str, Any],
    output_path: Path,
) -> None:
    baseline_summary = _build_method_summary("Nearest-positive baseline", baseline_payload)
    stronger_summary = _build_method_summary("Actionability-aware plausible-neighbor", stronger_payload)
    summary_frame = pd.DataFrame([baseline_summary, stronger_summary])

    baseline_case_frame = pd.DataFrame(
        {
            "case_index": [item["case_index"] for item in baseline_payload["recommendations"]],
            "graph_robustness": [item["graph_robustness"] for item in baseline_payload["recommendations"]],
            "method": "Nearest-positive baseline",
        }
    )
    stronger_case_frame = pd.DataFrame(
        {
            "case_index": [item["case_index"] for item in stronger_payload["recommendations"]],
            "graph_robustness": [item["graph_robustness"] for item in stronger_payload["recommendations"]],
            "method": "Actionability-aware plausible-neighbor",
        }
    )
    case_frame = pd.concat([baseline_case_frame, stronger_case_frame], ignore_index=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    colors = ["#9c6644", "#2a9d8f"]
    axes[0].bar(
        summary_frame["method"],
        summary_frame["average_graph_robustness"],
        color=colors,
        width=0.6,
    )
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Average Graph Robustness")
    axes[0].set_title("Method-Level Graph Robustness")
    axes[0].tick_params(axis="x", rotation=12)
    for idx, value in enumerate(summary_frame["average_graph_robustness"]):
        axes[0].text(idx, value + 0.03, f"{value:.2f}", ha="center", va="bottom", fontsize=10)

    rng = __import__("numpy").random.default_rng(42)
    method_positions = {method: idx for idx, method in enumerate(case_frame["method"].unique())}
    for method, color in zip(case_frame["method"].unique(), colors):
        subset = case_frame.loc[case_frame["method"] == method]
        x_center = method_positions[method]
        x_values = x_center + rng.uniform(-0.06, 0.06, size=len(subset))
        axes[1].scatter(
            x_values,
            subset["graph_robustness"],
            alpha=0.8,
            s=45,
            color=color,
            edgecolors="black",
            linewidths=0.4,
        )
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_ylabel("Per-Case Graph Robustness")
    axes[1].set_title("Distribution Across 25 Negative Cases")
    axes[1].set_xticks(list(method_positions.values()))
    axes[1].set_xticklabels(list(method_positions.keys()), rotation=12)

    fig.suptitle("Graph-Robustness Comparison for German Credit Recourse Methods", fontsize=13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run(
    baseline_path: str | Path,
    stronger_path: str | Path,
    table_csv_path: str | Path,
    table_md_path: str | Path,
    figure_path: str | Path,
    case_studies_path: str | Path,
) -> None:
    baseline_payload = _load_json(resolve_experiment_path(baseline_path))
    stronger_payload = _load_json(resolve_experiment_path(stronger_path))

    summary_rows = [
        _build_method_summary("Nearest-positive baseline", baseline_payload),
        _build_method_summary("Actionability-aware plausible-neighbor", stronger_payload),
    ]
    summary_frame = pd.DataFrame(summary_rows)

    table_csv_target = resolve_experiment_path(table_csv_path)
    table_md_target = resolve_experiment_path(table_md_path)
    table_csv_target.parent.mkdir(parents=True, exist_ok=True)
    summary_frame.to_csv(table_csv_target, index=False)
    table_md_target.write_text(_frame_to_markdown(summary_frame), encoding="utf-8")

    _build_graph_robustness_figure(
        baseline_payload=baseline_payload,
        stronger_payload=stronger_payload,
        output_path=resolve_experiment_path(figure_path),
    )

    selected_case_indices = [374, 814, 321, 735]
    case_study_text = _case_study_markdown(
        baseline_payload=baseline_payload,
        stronger_payload=stronger_payload,
        selected_case_indices=selected_case_indices,
    )
    case_studies_target = resolve_experiment_path(case_studies_path)
    case_studies_target.parent.mkdir(parents=True, exist_ok=True)
    case_studies_target.write_text(case_study_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dissertation-ready Chapter 5 artifacts.")
    parser.add_argument("--baseline", required=True, help="Baseline graph-scored recommendation file.")
    parser.add_argument("--stronger", required=True, help="Stronger comparator graph-scored recommendation file.")
    parser.add_argument("--table-csv", required=True, help="Output CSV table path inside experiments/.")
    parser.add_argument("--table-md", required=True, help="Output Markdown table path inside experiments/.")
    parser.add_argument("--figure", required=True, help="Output figure path inside experiments/.")
    parser.add_argument("--case-studies", required=True, help="Output case-study markdown path inside experiments/.")
    args = parser.parse_args()

    run(
        baseline_path=args.baseline,
        stronger_path=args.stronger,
        table_csv_path=args.table_csv,
        table_md_path=args.table_md,
        figure_path=args.figure,
        case_studies_path=args.case_studies,
    )
    print("Saved Chapter 5 dissertation artifacts.")


if __name__ == "__main__":
    main()
