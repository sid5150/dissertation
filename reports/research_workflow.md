# Research Workflow

This file tracks the first executable phase of the dissertation.

## Immediate Goal

Produce the first reproducible baseline results for the German Credit dataset:

1. load the raw dataset
2. preprocess it reproducibly
3. train Logistic Regression and Random Forest baselines
4. save classification metrics
5. use those outputs to freeze the Chapter 4 implementation details

## Current Scope

- primary dataset: German Credit
- baseline models: Logistic Regression and Random Forest
- no recourse generation yet
- no graph evaluation yet

## Expected Next Outputs

- `results/metrics/german_credit_baseline_metrics.json`
- dataset summary table
- split summary table
- initial model comparison table

## Command

Once dependencies are installed and the raw dataset is placed in `data/external/`, run:

```bash
PYTHONPATH=experiments/src python3 -m credit_recourse.cli.train_baselines --config experiments/configs/german_credit_baseline.json
```

