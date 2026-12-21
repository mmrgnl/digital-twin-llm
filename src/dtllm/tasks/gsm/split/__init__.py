"""Разбиение 38 оригиналов на tune / validation / control / test и манифест с хэшами (этап 4).

Модуль недоступен агенту и MCP-серверу: он знает закрытую папку и приватные seed-ы.
Запуск: `.venv/bin/python -m dtllm.tasks.gsm.split <команда>` (см. `__main__`).
"""

from .assign import (
    BAND_NAMES, CONTROL, COPIES_PER_CHAIN, FORCED_TUNE, MIN_TEST_H2, PARTS, QUOTAS, SPLIT_SEED,
    Assignment, SplitError, assign, size_band,
)

__all__ = ["BAND_NAMES", "CONTROL", "COPIES_PER_CHAIN", "FORCED_TUNE", "MIN_TEST_H2", "PARTS", "QUOTAS",
           "SPLIT_SEED", "Assignment", "SplitError", "assign", "size_band"]
