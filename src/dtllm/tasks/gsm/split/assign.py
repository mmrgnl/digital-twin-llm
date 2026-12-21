"""Разбиение 38 оригиналов на tune / validation / control / test (чистая функция, без файлов).

Правила (решение пользователя 2026-12-20, `docs/plan_mcp_agent.md`, этап 4):
- цепи 01-04 принудительно в tune; тривиальные 13 и 31 образуют control (в test не попадают);
- остальные 32 цепи: ещё 4 в tune, 8 в validation, 20 в test;
- стратификация по полосе размера (число стадий: <=60, 61-200, 201-700, >700) и признаку h2_selected;
- в test не меньше 8 цепей с h2_selected.

Алгоритм: 32 цепи сортируются по страте (полоса, h2), внутри страты порядок случайный
(`random.Random(f"{seed}:{draw}")`); затем 4 блока по 8 подряд идущих цепей, в каждом блоке
случайно 1 tune, 2 validation, 5 test. Если проверки не прошли, берётся следующая жеребьёвка
(`draw` + 1); номер принятой жеребьёвки записывается.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

SPLIT_SEED = 20261220  # публичный seed жеребьёвки
FORCED_TUNE = ("01", "02", "03", "04")
CONTROL = ("13", "31")
QUOTAS = {"tune": 4, "validation": 8, "test": 20}  # для оставшихся цепей
BAND_LIMITS = (60, 200, 700)
BAND_NAMES = ("<=60", "61-200", "201-700", ">700")
MIN_TEST_H2 = 8
MIN_VALIDATION_H2 = 2
PARTS = ("tune", "validation", "control", "test")
COPIES_PER_CHAIN = {"tune": 2, "validation": 2, "control": 1, "test": 3}


class SplitError(ValueError):
    pass


def size_band(n_stages: int) -> str:
    for limit, name in zip(BAND_LIMITS, BAND_NAMES):
        if n_stages <= limit:
            return name
    return BAND_NAMES[-1]


@dataclass(frozen=True)
class Assignment:
    parts: dict[str, list[str]]  # часть -> отсортированный список номеров цепей
    seed: int
    draw: int                    # номер принятой жеребьёвки (с нуля)

    def part_of(self, chain_id: str) -> str:
        for part, ids in self.parts.items():
            if chain_id in ids:
                return part
        raise KeyError(chain_id)


def _checks(parts: dict[str, list[str]], n_stages: dict[str, int], h2: dict[str, bool]) -> str | None:
    test_h2 = sum(h2[c] for c in parts["test"])
    if test_h2 < MIN_TEST_H2:
        return f"в test {test_h2} цепей h2_selected < {MIN_TEST_H2}"
    if sum(h2[c] for c in parts["validation"]) < MIN_VALIDATION_H2:
        return "в validation мало h2_selected"
    bands_test = {size_band(n_stages[c]) for c in parts["test"]}
    if len(bands_test) < len(BAND_NAMES):
        return "в test представлены не все полосы размера"
    return None


def assign(n_stages: dict[str, int], h2_selected: dict[str, bool], seed: int = SPLIT_SEED,
           max_draws: int = 10_000) -> Assignment:
    """Детерминированное разбиение. `n_stages`, `h2_selected`: номер цепи -> значение (все 38)."""
    ids = sorted(n_stages)
    if sorted(h2_selected) != ids:
        raise SplitError("n_stages и h2_selected заданы для разных наборов цепей")
    forced = set(FORCED_TUNE) | set(CONTROL)
    if not forced <= set(ids):
        raise SplitError("в данных нет принудительно размещаемых цепей")
    rest = [c for c in ids if c not in forced]
    if len(rest) != sum(QUOTAS.values()):
        raise SplitError(f"для жеребьёвки осталось {len(rest)} цепей, а квоты дают {sum(QUOTAS.values())}")
    g = math.gcd(*QUOTAS.values())
    block = len(rest) // g
    per_block = {p: q // g for p, q in QUOTAS.items()}
    last_reason = ""
    for draw in range(max_draws):
        rng = random.Random(f"{seed}:{draw}")
        shuffled = rest[:]
        rng.shuffle(shuffled)
        ordered = sorted(shuffled, key=lambda c: (BAND_NAMES.index(size_band(n_stages[c])), h2_selected[c]))
        parts: dict[str, list[str]] = {"tune": list(FORCED_TUNE), "validation": [], "control": list(CONTROL),
                                       "test": []}
        for b in range(g):
            chunk = ordered[b * block:(b + 1) * block]
            labels = [p for p, q in per_block.items() for _ in range(q)]
            rng.shuffle(labels)
            for c, p in zip(chunk, labels):
                parts[p].append(c)
        parts = {p: sorted(v) for p, v in parts.items()}
        last_reason = _checks(parts, n_stages, h2_selected) or ""
        if not last_reason:
            return Assignment(parts, seed, draw)
    raise SplitError(f"не найдена жеребьёвка за {max_draws} попыток: {last_reason}")
