"""Каркас конфигов экспериментов: загрузка YAML, бюджет, каталог прогона.

Общая часть для всех семейств. Специфика конфига (какие экземпляры, какие методы)
проверяется в `tasks/<семейство>`. Результаты эксперимента пишутся в
`derived/experiments/<семейство>/<run_id>/`.
"""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from .budget import Budget
from .paths import DERIVED_DIR

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_BUDGET_KEYS = frozenset({"max_evaluations", "max_reads", "max_model_calls", "max_seconds", "max_tokens"})


class ConfigError(ValueError):
    """Конфиг эксперимента некорректен."""


def load_config(path: Path, required: Sequence[str] = ()) -> dict[str, Any]:
    """Читает YAML-конфиг (верхний уровень — словарь) и проверяет обязательные ключи."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"{path}: ошибка YAML: {error}") from error
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: верхний уровень должен быть словарём.")
    missing = [key for key in required if key not in data]
    if missing:
        raise ConfigError(f"{path}: нет ключей: {', '.join(missing)}.")
    if not isinstance(data.get("run_id"), str) or not _RUN_ID.match(data["run_id"]):
        raise ConfigError(f"{path}: run_id обязателен (буквы, цифры, '.', '_', '-').")
    return data


def budget_from_config(section: Mapping[str, Any] | None) -> Budget:
    section = dict(section or {})
    unknown = set(section) - _BUDGET_KEYS
    if unknown:
        raise ConfigError(f"budget: неизвестные ключи {sorted(unknown)}.")
    try:
        return Budget(**section)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"budget: {error}") from error


def run_dir(family: str, run_id: str, base: Path | None = None) -> Path:
    """Путь каталога прогона `derived/experiments/<family>/<run_id>` (не создаёт)."""
    return Path(base or DERIVED_DIR) / "experiments" / family / run_id


def new_run_dir(family: str, run_id: str, base: Path | None = None) -> Path:
    """Создаёт каталог прогона; существующий не перезаписывается."""
    path = run_dir(family, run_id, base)
    path.mkdir(parents=True, exist_ok=False)
    return path
