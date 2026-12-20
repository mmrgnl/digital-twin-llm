"""Общие пути проекта: корень репозитория, производные данные, закрытая папка.

Закрытая папка только вычисляется (путь), при импорте и вызове не создаётся.
Пути данных конкретного двойника лежат в `tasks/<семейство>/paths.py`.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DERIVED_DIR = REPO_ROOT / "derived"

CLOSED_DIR_ENV = "DTLLM_CLOSED_DIR"
DEFAULT_CLOSED_DIR = Path("~/digital_twin_closed/A")


def closed_dir() -> Path:
    """Путь к закрытой папке (из DTLLM_CLOSED_DIR или по умолчанию). Не создаёт её."""
    value = os.environ.get(CLOSED_DIR_ENV)
    return Path(value).expanduser() if value else DEFAULT_CLOSED_DIR.expanduser()
