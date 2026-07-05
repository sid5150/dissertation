# Credit Recourse Experiments

This directory contains the reproducible experiment setup, Python implementation, and run configurations for the dissertation study on trustworthy counterfactual recourse for credit risk assessment under causal graph uncertainty.

It is intended to be publishable as a standalone GitHub repository focused on experiment setup and code rather than thesis packaging files.

## Intended Layout

- `src/credit_recourse/`
  - authoritative Python package for the dissertation experiments
- `src/credit_recourse/data/`
  - data loading, cleaning, and preprocessing code
- `src/credit_recourse/models/`
  - predictive credit-risk models
- `src/credit_recourse/recourse/`
  - counterfactual or recourse generation methods
- `src/credit_recourse/causal/`
  - causal graph definitions, uncertainty handling, and intervention logic
- `src/credit_recourse/evaluation/`
  - metrics for validity, sparsity, plausibility, actionability, robustness, and graph sensitivity
- `src/credit_recourse/cli/`
  - command-line entry points for reproducible runs
- `notebooks/`
  - exploratory or presentation notebooks
- `configs/`
  - experiment settings, graph variants, and run parameters
- `data/external/`
  - raw downloaded datasets; do not rely on this being committed
- `data/interim/`
  - temporary transformed data
- `data/processed/`
  - cleaned datasets ready for modelling
- `results/figures/`
  - output figures for the dissertation
- `results/tables/`
  - output result tables
- `results/metrics/`
  - machine-readable evaluation outputs
- `results/case_studies/`
  - selected recourse examples used in discussion
- `reports/`
  - experiment summaries or run notes
- `tests/`
  - checks for data, metrics, and pipeline reliability

## What This Repository Tracks

- `src/credit_recourse/`
  - the main implementation package
- `configs/`
  - experiment, graph, and actionability configuration files
- `reports/`
  - short experiment summaries and workflow notes
- `requirements.txt`
  - Python dependency list

## What This Repository Does Not Track

- local virtual environments
- downloaded raw datasets beyond placeholder README files
- generated figures, case-study JSON files, and other run outputs
- machine-specific cache files

## Practical Rule

Treat `src/` as the authoritative implementation and `notebooks/` as analysis or demonstration layers built on top of it.

## Current Baseline Pipeline

The first runnable pipeline is the baseline model training command for German Credit:

```bash
PYTHONPATH=experiments/src python3 -m credit_recourse.cli.train_baselines --config experiments/configs/german_credit_baseline.json
```

Before running it:

1. install the packages listed in `experiments/requirements.txt`
2. place the German Credit dataset in `experiments/data/external/`

## Current Recourse Commands

Nearest-positive baseline:

```bash
PYTHONPATH=experiments/src experiments/.venv/bin/python -m credit_recourse.cli.generate_recourse_baseline --config experiments/configs/german_credit_recourse_baseline.json
```

Actionability-aware plausible-neighbor comparator:

```bash
PYTHONPATH=experiments/src experiments/.venv/bin/python -m credit_recourse.cli.generate_recourse_actionable_neighbor --config experiments/configs/german_credit_recourse_actionable_neighbor.json
```

Graph-wise acceptability scoring:

```bash
PYTHONPATH=experiments/src experiments/.venv/bin/python -m credit_recourse.cli.score_graph_acceptability --recommendations results/case_studies/german_credit_actionable_neighbor_recourse.json --graphs configs/german_credit_graph_scenarios.json --output results/case_studies/german_credit_actionable_neighbor_graph_scored.json
```

## GitHub Publishing Note

The repository is designed to publish code and experiment setup cleanly. Raw datasets and bulky generated outputs should be regenerated locally rather than committed to Git.
