"""Общие функции данных курсового проекта GNN.

Источник истины по признакам: data/package/tables/field_dictionary.csv.

Разрешённые сырые поля стадий (RAW_STAGE_FIELDS) — единственные поля, которые
видят модели (табличные — через агрегаты, GIN — как признаки вершин).
Запрещено в признаках моделей: рёбра и их число, степени, rel_depth, branching,
GSM-агрегаты по графу (cum_cost/cum_std/max_time/coef), S/SI, статусы и стоимости
решателя, имена стадий и их порядок, служебные поля копий (seed, rename).

Структурные величины (branching, n_edges, ...) вычисляются здесь же, но идут
только в индекс датасета для split/H2 — в признаки моделей не попадают
(исключение — отдельная диагностика LightGBM+structure, явно помеченная).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from dtllm.tasks.gsm.canon.load import load_chain_file

REPO_ROOT = Path(__file__).resolve().parents[3]
COURSE_DIR = REPO_ROOT / "course" / "gnn"
DATA_DIR = COURSE_DIR / "data"
PACKAGE_DIR = DATA_DIR / "package"
RESULTS_DIR = COURSE_DIR / "results"

# Сырые поля стадий, разрешённые как признаки (без структуры графа).
RAW_STAGE_FIELDS = [
    "stage_time",
    "stage_cost",
    "avg_demand",
    "std_dev_demand",
    "service_level",
    "max_service_time",
    "stage_time_std",
]

# Агрегаты для табличных моделей.
AGG_FUNCS = ("sum", "mean", "std", "min", "max")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_canon(path: Path):
    """Канон -> (chain, stages_data, arcs). stages_data: список dict сырых полей."""
    chain = load_chain_file(path)
    stages = []
    for s in chain.stages:
        stages.append({f: getattr(s, f) for f in RAW_STAGE_FIELDS})
    arcs = [(a, b) for a, b in chain.arcs]
    return chain, stages, arcs


def structure_stats_ids(stage_ids: list[str], arcs: list[tuple[str, str]]) -> dict:
    """Структурные величины — ТОЛЬКО для split/H2/индекса, не признаки моделей."""
    """Структура по списку id стадий и дугам (только split/H2/индекс)."""
    n = len(stage_ids)
    out_deg = {i: 0 for i in stage_ids}
    in_deg = {i: 0 for i in stage_ids}
    for a, b in arcs:
        out_deg[a] += 1
        in_deg[b] += 1
    outs = np.array([out_deg[i] for i in stage_ids])
    ins = np.array([in_deg[i] for i in stage_ids])
    return {
        "n_stages": n,
        "n_edges": len(arcs),
        "max_out_degree": int(outs.max()) if n else 0,
        "max_in_degree": int(ins.max()) if n else 0,
        "n_sources": int((ins == 0).sum()),
        "n_clients": int((outs == 0).sum()),
        "branching": float((outs > 1).mean()) if n else 0.0,
    }


def node_features(stages: list[dict]) -> np.ndarray:
    """Матрица признаков вершин (n_stages, 8): 7 сырых полей + индикатор
    пропуска stage_time_std. Пропуск stage_time_std кодируется 0."""
    X = np.zeros((len(stages), len(RAW_STAGE_FIELDS) + 1), dtype=np.float64)
    for j, f in enumerate(RAW_STAGE_FIELDS):
        for i, s in enumerate(stages):
            v = s.get(f)
            if v is None:
                X[i, j] = 0.0
                if f == "stage_time_std":
                    X[i, -1] = 1.0
            else:
                X[i, j] = float(v)
    return X


def _agg(values: np.ndarray) -> dict[str, float]:
    return {
        "sum": float(values.sum()),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def tabular_features(stages: list[dict]) -> dict[str, float]:
    """Табличные признаки без структуры графа.

    Префикс набора: <field>_<agg>. Дополнительно n_stages, доля пропусков
    stage_time_std и три совместных агрегата параметров одной стадии
    (без графа): sum(stage_cost*stage_time), sum(stage_cost*sqrt(stage_time)),
    sum(std_dev_demand^2).
    """
    n = len(stages)
    feats: dict[str, float] = {"n_stages": float(n)}
    cols = {f: np.array([ (s.get(f) if s.get(f) is not None else 0.0) for s in stages],
                        dtype=np.float64) for f in RAW_STAGE_FIELDS}
    for f, v in cols.items():
        for name, val in _agg(v).items():
            feats[f"{f}_{name}"] = val
    feats["stage_time_std_missing_share"] = float(
        np.mean([1.0 if s.get("stage_time_std") is None else 0.0 for s in stages]))
    feats["sum_cost_x_time"] = float((cols["stage_cost"] * cols["stage_time"]).sum())
    feats["sum_cost_x_sqrt_time"] = float((cols["stage_cost"] * np.sqrt(cols["stage_time"])).sum())
    feats["sum_demand_var"] = float((cols["std_dev_demand"] ** 2).sum())
    return feats


# Списки колонок наборов признаков (строятся от tabular_features).
def core_feature_names(feats: dict[str, float]) -> list[str]:
    """Core: n_stages + агрегаты stage_time и stage_cost."""
    names = ["n_stages"]
    for f in ("stage_time", "stage_cost"):
        names += [f"{f}_{a}" for a in AGG_FUNCS]
    return [n for n in names if n in feats]


def full_feature_names(feats: dict[str, float]) -> list[str]:
    """Full: все агрегаты сырых полей + совместные агрегаты стадии."""
    return sorted(feats.keys())


def read_solution(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
