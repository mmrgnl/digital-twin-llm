"""Пути данных семейства B (SALBP-1): исходные данные, канон, схемы, производные эталоны, закрытая папка."""

import os
from pathlib import Path

from dtllm.core.paths import DERIVED_DIR, REPO_ROOT

__all__ = [
    "REPO_ROOT", "DERIVED_DIR", "DATA_B_DIR", "SCHOLL_DIR", "SCHOLL_GRAPHS_DIR", "SCHOLL_XLSX",
    "OTTO_DIR", "CANON_B_DIR", "SCHEMAS_DIR", "REFERENCE_B_DIR", "CLOSED_B_ENV", "DEFAULT_CLOSED_B_DIR",
    "closed_dir_b", "SPLIT_B_YAML", "PUBLIC_CANON_B_DIR", "PUBLIC_REF_B_DIR",
]

DATA_B_DIR = REPO_ROOT / "data" / "B_salbp"
SCHOLL_DIR = DATA_B_DIR / "scholl_1993" / "SALBP-data-sets"
SCHOLL_GRAPHS_DIR = SCHOLL_DIR / "precedence graphs"
SCHOLL_XLSX = SCHOLL_DIR / "SALBP data sets.xlsx"
OTTO_DIR = DATA_B_DIR / "otto_2013" / "SALBP_benchmark"
CANON_B_DIR = REPO_ROOT / "canon" / "B"
SCHEMAS_DIR = REPO_ROOT / "schemas"
REFERENCE_B_DIR = DERIVED_DIR / "reference" / "B"
# возмущённые копии открытых частей (tune, validation) и их эталоны: вне git
PUBLIC_CANON_B_DIR = DERIVED_DIR / "canon" / "B_perturbed"
PUBLIC_REF_B_DIR = REFERENCE_B_DIR / "exact_perturbed"
SPLIT_B_YAML = REPO_ROOT / "experiments" / "salbp" / "split_B.yaml"

CLOSED_B_ENV = "DTLLM_CLOSED_DIR_B"
DEFAULT_CLOSED_B_DIR = Path("~/digital_twin_closed/B")


def closed_dir_b() -> Path:
    """Закрытая папка семейства B (из DTLLM_CLOSED_DIR_B или по умолчанию). Не создаёт её."""
    value = os.environ.get(CLOSED_B_ENV)
    return Path(value).expanduser() if value else DEFAULT_CLOSED_B_DIR.expanduser()
