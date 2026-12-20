"""Пути данных семейства A (цепи поставок GSM): исходные данные, канон, схемы.

Общие пути (`REPO_ROOT`, `DERIVED_DIR`, закрытая папка) берутся из `dtllm.core.paths`.
"""

from dtllm.core.paths import CLOSED_DIR_ENV, DEFAULT_CLOSED_DIR, DERIVED_DIR, REPO_ROOT, closed_dir

__all__ = [
    "REPO_ROOT", "DERIVED_DIR", "CLOSED_DIR_ENV", "DEFAULT_CLOSED_DIR", "closed_dir",
    "DATA_A_DIR", "WILLEMS_XLS", "CANON_A_DIR", "SCHEMAS_DIR",
]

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
