from __future__ import annotations

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PACKAGE_ROOT.parent
EXPERIMENTS_ROOT = SRC_ROOT.parent
PROJECT_ROOT = EXPERIMENTS_ROOT.parent


def resolve_experiment_path(relative_path: str | Path) -> Path:
    return EXPERIMENTS_ROOT / Path(relative_path)

