"""Пути проекта: данные, канон, производные файлы, закрытая папка.

Закрытая папка только вычисляется (путь), при импорте не создаётся.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_A_DIR = (
    REPO_ROOT
    / "data"
    / "A_willems38_moncayo"
    / "moncayo_gsm_inventory"
    / "LuisMoncayo-Guaranteed-Servive-Time-Inventory-Model-356c3ec"
)
WILLEMS_XLS = DATA_A_DIR / "supply_chains_data" / "MSOM-06-038-R2 Data Set in Excel.xls"
CANON_A_DIR = REPO_ROOT / "canon" / "A"
SCHEMAS_DIR = REPO_ROOT / "schemas"
DERIVED_DIR = REPO_ROOT / "derived"

CLOSED_DIR_ENV = "DTLLM_CLOSED_DIR"
DEFAULT_CLOSED_DIR = Path("~/digital_twin_closed/A")


def closed_dir() -> Path:
    """Путь к закрытой папке (из DTLLM_CLOSED_DIR или по умолчанию). Не создаёт её."""
    value = os.environ.get(CLOSED_DIR_ENV)
    return Path(value).expanduser() if value else DEFAULT_CLOSED_DIR.expanduser()
