"""Чтение наборов из репозитория SIRL (data/D_optmodel/, вне Git) и проверка ответа.

`questions` отдаёт только тексты: ими пользуется сервер эпизодов. `answers` читает только подсчёт результатов.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from dtllm.core.paths import REPO_ROOT

DATA_DIR = REPO_ROOT / "data" / "D_optmodel" / "sirl_test_data"
FILES = {
    "industryor": ("IndustryOR_fixedV2.json", "cc3da8bc3948d085bb24d6458e52cf02", 100),
    "optmath": ("OptMATH_Bench_166.jsonl", "2691f3e9ccfdc4ab8fa7af40fc46bea1", 166),
    "mamo_complex": ("MAMO_ComplexLP_fixed.jsonl", "db1142b6a583664111d4f299c8da1a40", 203),
}
TUNE_SETS = ("mamo_complex",)          # остальные наборы: test
TOLERANCES = (1e-6, 1e-4, 1e-3)        # первая главная


def _rows(name: str, data_dir: Path | None = None) -> list[dict]:
    file, md5, n = FILES[name]
    raw = ((data_dir or DATA_DIR) / file).read_bytes()
    if hashlib.md5(raw).hexdigest() != md5:
        raise ValueError(f"{file}: контрольная сумма не совпала со снимком 2026-12-23")
    # все три файла JSONL, в том числе с расширением .json; splitlines нельзя: он режет по U+2028 внутри строк
    rows = [json.loads(s) for s in raw.decode("utf-8").split("\n") if s.strip()]
    if len(rows) != n:
        raise ValueError(f"{file}: задач {len(rows)}, ожидалось {n}")
    return rows


def questions(name: str) -> list[str]:
    return [r["en_question"] for r in _rows(name)]


def parse_number(value) -> float | None:
    """Число или None (ответ вида «No Best Solution» или мусор)."""
    try:
        x = float(str(value).replace(",", "").strip())
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def answers(name: str) -> list[float | None]:
    return [parse_number(r["en_answer"]) for r in _rows(name)]


def correct(got: float | None, expected: float | None, tol: float = TOLERANCES[0]) -> bool:
    """Как в arXiv 2609.34427, C.4: |o - o*| / (|o*| + 1e-6) < tol. Нет числа в эталоне: верно, если числа нет и у нас."""
    if got is None or expected is None:
        return got is None and expected is None
    return abs(got - expected) / (abs(expected) + 1e-6) < tol
