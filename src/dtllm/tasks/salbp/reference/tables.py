"""Таблицы эталонов из литературы: Scholl (xlsx «SALBP-1 data set») и Otto и др. (Summary).

Метки достоверности: значения читаются из файлов, скачанных с сайтов авторов (источник
первичный, но это значения, полученные решателем SALOME авторов, а не наша проверка);
наша независимая проверка — `exact/` и `reference/compare.py`.

Scholl: m* известен у 268 из 269 экземпляров; у Wee-Mag при c = 47 дан диапазон [32, 33].
Otto: оптимум известен там, где LB = UB (SALOME, лимит 20 с).
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass

import openpyxl

from dtllm.tasks.salbp.paths import OTTO_DIR, SCHOLL_GRAPHS_DIR, SCHOLL_XLSX

SCHOLL_SALOME_NOTE = "SALOME-1, лимит 3600 с, P4 3 ГГц (Scholl, Klein 1999); xlsx сайта assembly-line-balancing.de"
OTTO_SALOME_NOTE = "SALOME, лимит 20 с (Otto и др. 2013)"


@dataclass(frozen=True)
class LitRow:
    """Литературное значение для экземпляра: оптимум (если LB = UB) или границы."""

    instance_id: str
    lb: int
    ub: int
    proven: bool  # оптимум доказан авторами (LB = UB)
    cpu_seconds: float | None = None

    @property
    def optimum(self) -> int | None:
        return self.lb if self.lb == self.ub else None


def _to_int(v) -> int:
    return int(round(float(v)))


def _graph_files() -> dict[str, str]:
    """Имя графа (нижний регистр) -> имя файла .IN2 по листу «Precedence graphs»."""
    wb = openpyxl.load_workbook(SCHOLL_XLSX, read_only=True, data_only=True)
    out = {}
    for r in wb["Precedence graphs"].iter_rows(values_only=True):
        if r[0] and str(r[0]).upper().endswith(".IN2") and r[1]:
            out[str(r[1]).strip().lower()] = str(r[0]).strip()
    # запасной путь: если лист изменится, имена не совпадут и ошибка будет явной
    return out


def scholl_instance_id(file_name: str, cycle_time: int) -> str:
    stem = file_name.rsplit(".", 1)[0].lower().replace("-", "_")
    return f"{stem}_c{cycle_time}"


@functools.cache
def scholl_rows() -> tuple[tuple[str, int, LitRow], ...]:
    """(файл .IN2, время такта, литературная строка) для 269 экземпляров SALBP-1."""
    files = _graph_files()
    wb = openpyxl.load_workbook(SCHOLL_XLSX, read_only=True, data_only=True)
    out = []
    for r in wb["SALBP-1 data set"].iter_rows(values_only=True):
        name, c = r[0], r[1]
        if not isinstance(name, str) or not isinstance(c, (int, float)):
            continue
        fname = files.get(name.strip().lower())
        if fname is None:
            raise ValueError(f"граф {name!r} отсутствует на листе Precedence graphs")
        c = _to_int(c)
        lb, ub = _to_int(r[4]), _to_int(r[5])
        m_star = r[2]
        if isinstance(m_star, (int, float)):
            lb = ub = _to_int(m_star)  # m* известен
        else:
            m = re.match(r"^\[\s*(\d+)\s*,\s*(\d+)\s*\]$", str(m_star))
            if not m:
                raise ValueError(f"не удалось разобрать m*: {m_star!r}")
            lb, ub = int(m.group(1)), int(m.group(2))
        cpu = float(r[9]) if isinstance(r[9], (int, float)) else None
        out.append((fname, c, LitRow(scholl_instance_id(fname, c), lb, ub, lb == ub, cpu)))
    return tuple(out)


def scholl_reference() -> dict[str, LitRow]:
    return {row.instance_id: row for _, _, row in scholl_rows()}


OTTO_SETS = {
    # набор -> (zip, xlsx, префикс идентификатора)
    "otto2013_n20": ("small data set_n=20.zip", "Details of the small data set (n=20).xlsx", "n20"),
    "otto2013_n50": ("medium data set_n=50.zip", "Details of the medium data set (n=50 and n=50permuted).xlsx", "n50"),
    "otto2013_n50perm": ("medium data set_n=50permuted.zip", "Details of the medium data set (n=50 and n=50permuted).xlsx", "n50"),
    "otto2013_n100": ("large data set_n=100.zip", "Details of the large data set (n=100).xlsx", "n100"),
    "otto2013_n1000": ("very large data set_n=1000.zip", "Details of the very large data set (n=1000).xlsx", "n1000"),
}


def otto_instance_id(file_stem: str) -> str:
    """`instance_n=20_17` -> `n20_17`; `instance_n=50_100p10` -> `n50_100p10`."""
    m = re.match(r"^instance_n=(\d+)_(\d+(?:p\d+)?)$", file_stem)
    if not m:
        raise ValueError(f"неожиданное имя файла Otto: {file_stem!r}")
    return f"n{m.group(1)}_{m.group(2)}"


@functools.cache
def otto_reference(set_name: str) -> dict[str, LitRow]:
    """instance_id -> LitRow для набора Otto по листу Summary."""
    _, xlsx, _ = OTTO_SETS[set_name]
    wb = openpyxl.load_workbook(OTTO_DIR / xlsx, read_only=True, data_only=True)
    rows = list(wb["Summary"].iter_rows(values_only=True))
    header = [str(h).strip().lower() if h is not None else "" for h in rows[1]]

    def col(*needles: str) -> int:
        for k, h in enumerate(header):
            if all(n in h for n in needles):
                return k
        raise ValueError(f"в Summary нет колонки {needles}")

    c_file, c_lb, c_ub = col("filename"), col("lower bound"), col("upper bound")
    out = {}
    for r in rows[2:]:
        fn = r[c_file]
        if not isinstance(fn, str) or not isinstance(r[c_lb], (int, float)):
            continue
        iid = otto_instance_id(fn.strip())
        lb, ub = _to_int(r[c_lb]), _to_int(r[c_ub])
        out[iid] = LitRow(iid, lb, ub, lb == ub)
    return out
