# German Credit Baseline Summary

## Run Status

Completed successfully with the local experiment virtual environment on June 29, 2026.

## Dataset Snapshot

- rows: 1000
- columns: 21
- target column: `class`
- class distribution:
  - `1` favorable / good credit: 700
  - `0` unfavorable / bad credit: 300

## Feature Snapshot

- raw predictive features: 20
- categorical features: 13
- numeric features: 7

## Baseline Model Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.705 | 0.776 | 0.814 | 0.794 | 0.759 |
| Random Forest | 0.750 | 0.781 | 0.893 | 0.833 | 0.805 |

## Interpretation

The baseline run is strong enough to support the next dissertation stages. Random Forest currently performs better than Logistic Regression on accuracy, F1, and ROC-AUC, while also showing higher recall for the favorable class. This suggests that Random Forest is a good candidate for the main recourse experiments, with Logistic Regression retained as the interpretable baseline comparator.

## Immediate Next Research Steps

1. freeze the German Credit actionability table
2. freeze the three graph scenarios using the selected variable subset
3. implement the first recourse baseline
4. generate recommendation-level outputs for graph-wise evaluation
