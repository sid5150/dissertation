# German Credit Recourse Comparison Summary

## Compared Methods

1. `nearest_positive_baseline`
2. `actionability_aware_plausible_neighbor`

Both methods were evaluated on the same 25 negatively predicted German Credit test instances using the Random Forest baseline model.

## Method Intent

The nearest-positive baseline copies the closest observed positive example in transformed feature space. This is useful as a simple associational comparator, but it does not actively minimise impractical feature changes.

The actionability-aware plausible-neighbor comparator first searches for nearby positive donor cases and then applies only actionable feature changes incrementally until the prediction flips. This makes it a stronger comparator because it preserves plausibility through observed donor values while reducing unnecessary feature changes.

## Pre-Graph Comparison

| Method | Average Changed Features | Immutable Violations Present | Practical Character |
|---|---:|---:|---|
| Nearest-positive baseline | 9.16 | Yes | Broad profile copying with many weakly actionable changes |
| Actionability-aware plausible-neighbor | 1.20 | No in 24/25 strong cases, with one graph-sensitive conditional case | Focused actionable donor-based changes |

## Graph-Wise Acceptability Comparison

| Method | Average Graph Robustness | Fully Robust Recommendations | Zero-Robustness Recommendations |
|---|---:|---:|---:|
| Nearest-positive baseline | 0.00 | 0 / 25 | 25 / 25 |
| Actionability-aware plausible-neighbor | 0.96 | 24 / 25 | 1 / 25 |

## Failure Pattern Comparison

### Nearest-Positive Baseline

The graph scorer identified three dominant failure patterns:

- immutable feature violations
- direct changes to non-actionable-derived variables
- conditionally actionable changes without plausible upstream support

These results are consistent with the dissertation’s central critique of naive recourse: the method can flip predictions, but it often does so by copying whole positive profiles rather than by producing borrower-facing recommendations that are trustworthy.

### Actionability-Aware Plausible-Neighbor Comparator

The stronger comparator removed almost all of the baseline’s major failure modes. Its remaining weak case relied on multiple conditionally actionable variables such as `credit_amount` and `installment_rate` without changing an upstream support variable under the assumed graphs. This is a useful result rather than a problem, because it shows that graph uncertainty still matters even after actionability-aware recourse design.

## Dissertation-Relevant Interpretation

The comparison already provides a strong Chapter 5 argument:

1. Prediction-flipping recourse alone is not sufficient.
2. Actionability-aware generation materially improves recommendation trustworthiness.
3. Graph-wise evaluation remains valuable even for a stronger comparator, because it can still identify residual structurally weak recommendations.

## Key Files

- baseline recommendations: `results/case_studies/german_credit_nearest_positive_recourse.json`
- stronger comparator recommendations: `results/case_studies/german_credit_actionable_neighbor_recourse.json`
- baseline graph scoring: `results/case_studies/german_credit_nearest_positive_graph_scored.json`
- stronger comparator graph scoring: `results/case_studies/german_credit_actionable_neighbor_graph_scored.json`
