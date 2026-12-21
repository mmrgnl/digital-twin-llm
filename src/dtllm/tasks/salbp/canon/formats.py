"""Разбор исходных форматов SALBP: .IN2 (Scholl 1993) и .alb (Otto и др. 2013).

Оба парсера возвращают (times, edges): `times[i]` — время задачи i+1, `edges` — прямые
отношения предшествования (i, j) с номерами с единицы, в порядке файла без дубликатов.
Время такта в `.IN2` не хранится (его берут из таблицы Scholl), в `.alb` он есть.
"""

from __future__ import annotations

import re


class FormatError(ValueError):
    """Исходный файл не соответствует формату."""


def _dedup(edges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    seen: set[tuple[int, int]] = set()
    out = []
    for e in edges:
        if e not in seen:
            seen.add(e)
            out.append(e)
    return out


def _check(times: list[int], edges: list[tuple[int, int]], where: str) -> None:
    n = len(times)
    for i, j in edges:
        if not (1 <= i <= n and 1 <= j <= n) or i == j:
            raise FormatError(f"{where}: некорректное ребро {i},{j} при n={n}")


def parse_in2(text: str, where: str = "in2") -> tuple[list[int], list[tuple[int, int]]]:
    """Формат Scholl: n; n времён; пары `i,j`; необязательный маркер `-1,-1`; далее примечания."""
    lines = [ln.strip() for ln in text.replace("\x1a", "").splitlines()]
    lines = [ln for ln in lines if ln != ""]
    try:
        n = int(lines[0])
        times = [int(lines[1 + k]) for k in range(n)]
    except (ValueError, IndexError) as exc:
        raise FormatError(f"{where}: не удалось прочитать n и времена задач") from exc
    edges: list[tuple[int, int]] = []
    pair = re.compile(r"^(-?\d+)\s*,\s*(-?\d+)$")
    for ln in lines[1 + n:]:
        m = pair.match(ln)
        if not m:
            break  # примечания после данных
        i, j = int(m.group(1)), int(m.group(2))
        if (i, j) == (-1, -1):
            break
        edges.append((i, j))
    edges = _dedup(edges)
    _check(times, edges, where)
    return times, edges


_SECTION = re.compile(r"^<([^>]+)>\s*$")


def parse_alb(text: str, where: str = "alb") -> tuple[list[int], list[tuple[int, int]], int]:
    """Формат Otto и др.: секции `<number of tasks>`, `<cycle time>`, `<task times>`,
    `<precedence relations>`, `<end>`. Возвращает (times, edges, cycle_time)."""
    sections: dict[str, list[str]] = {}
    current = None
    for raw in text.splitlines():
        ln = raw.strip()
        m = _SECTION.match(ln)
        if m:
            current = m.group(1).strip().lower()
            sections.setdefault(current, [])
        elif ln and current is not None:
            sections[current].append(ln)
    try:
        n = int(sections["number of tasks"][0])
        cycle = int(sections["cycle time"][0])
        times = [0] * n
        seen = set()
        for ln in sections["task times"]:
            a, b = ln.split()
            k = int(a)
            if not 1 <= k <= n or k in seen:
                raise FormatError(f"{where}: некорректный номер задачи {k}")
            seen.add(k)
            times[k - 1] = int(b)
        if len(seen) != n:
            raise FormatError(f"{where}: времена заданы не для всех задач")
        edges = []
        for ln in sections.get("precedence relations", []):
            a, b = ln.split(",")
            edges.append((int(a), int(b)))
    except (KeyError, ValueError, IndexError) as exc:
        raise FormatError(f"{where}: не удалось разобрать файл") from exc
    edges = _dedup(edges)
    _check(times, edges, where)
    return times, edges, cycle
