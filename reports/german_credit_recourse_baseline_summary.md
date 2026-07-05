# German Credit Recourse Baseline Summary

## Run Status

Completed successfully on a 25-case sample of negatively predicted German Credit test instances using the Random Forest baseline.

## Baseline Method

The current recourse baseline is a nearest-positive-instance method:

1. train the predictive model
2. identify negatively predicted test cases
3. find the nearest positive training instance in transformed feature space
4. use the neighbor profile as the candidate recourse target

This is intentionally simple and should be interpreted as a weak-to-moderate associational baseline rather than a final trustworthy recourse method.

## Immediate Quantitative Signals

- recommendations analysed: 25
- average changed features per recommendation: 9.16
- recommendations with immutable violations: 4

### Changed Feature Categories Across All Recommendations

| Category | Count |
|---|---:|
| Conditionally actionable | 81 |
| Directly actionable | 30 |
| High-effort | 65 |
| Immutable | 6 |
| Non-actionable derived | 47 |

## Early Interpretation

Even at this early stage, the baseline is already producing a useful research signal. The recommendations often require many simultaneous feature changes, and a substantial share of those changes fall into high-effort, conditionally actionable, or non-actionable-derived categories. In addition, some recommendations still alter immutable features despite the attempt to prefer immutable-matching neighbors. This is exactly the kind of behavior the dissertation is meant to expose.

These results support the core dissertation argument:

- decision-flipping recourse is not sufficient on its own
- actionability screening is necessary
- simple associational baselines can look valid while remaining weak from a trustworthiness perspective

## Next Research Steps

1. add a stronger plausibility-aware comparator
2. convert the graph scenarios into executable acceptability checks
3. score the generated recommendations for graph-robustness
4. select 3 to 5 representative case studies for Chapter 5
