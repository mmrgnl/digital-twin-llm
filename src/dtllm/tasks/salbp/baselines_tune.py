"""Настройка простых методов B на tune, проверка на validation, выбор лучшего простого метода для H3.

    .venv/bin/python -m dtllm.tasks.salbp.baselines_tune [--date ГГГГ-ММ-ДД] [--workers N] [--ks 20 50 200]

Для каждого метода небольшая сетка гиперпараметров (`GRIDS`) прогоняется на единицах tune (оригиналы и
копии) при каждом K; по каждому (метод, K) выбирается конфигурация с лучшим показателем на tune. Затем
выбранные конфигурации прогоняются на validation (другие seed-ы). Показатель: доля единиц с m = m*
(успех H1), усреднённая по кластерам (оригинал и его копии: один кластер); при равенстве меньше средний
разрыв `m - m*` в станциях. Test не читается и не запускается. Результаты:
derived/experiments/salbp/baselines_tune/<дата>/ (results.csv, summary.csv, selected.json, report.md).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import fmean

from dtllm.tasks.salbp.paths import DERIVED_DIR
from dtllm.tasks.salbp.search import METHOD_NAMES, STOCHASTIC, run_method
from dtllm.tasks.salbp.units import Unit, list_units

KS = (20, 50, 200)
TUNE_SEEDS = (0, 1, 2)
VALIDATION_SEEDS = (1000, 1001, 1002)
OUT_BASE = DERIVED_DIR / "experiments" / "salbp" / "baselines_tune"


def _grid(**axes) -> list[dict]:
    keys = list(axes)
    return [dict(zip(keys, values, strict=True)) for values in product(*axes.values())]


GRIDS: dict[str, list[dict]] = {
    "priority_rules": [{}],
    "random_priority": _grid(rule=("positional_weight", "backward_positional_weight", "most_successors"),
                             noise=(0.1, 0.3, 1.0), orientation=("station", "task")),
    "local_search": _grid(start=("common", "rules"), swap_prob=(0.1, 0.4), focus=(0.2, 0.7), patience=(20, 60)),
    "simulated_annealing": [{"start": s, "t0": t0, "t_final": t0 / 50, "focus": f}
                            for s in ("common", "rules") for t0 in (0.02, 0.1) for f in (0.3, 0.7)],
}


def config_id(method: str, params: dict) -> str:
    return method + ":" + (",".join(f"{k}={v}" for k, v in sorted(params.items())) or "-")


def _seeds(method: str, seeds: tuple[int, ...]) -> tuple[int, ...]:
    return seeds if method in STOCHASTIC else seeds[:1]


def _job(job: dict) -> list[dict]:
    unit: Unit = job["unit"]
    inst = unit.load()
    rows = []
    for method, params in job["configs"]:
        cid = config_id(method, params)
        for seed in _seeds(method, job["seeds"]):
            for k in job["ks"]:
                r = run_method(inst, method, k, seed=seed, params=params)
                best = r.best_stations
                rows.append({
                    "stage": job["stage"], "method": method, "config": cid,
                    "params": json.dumps(params, sort_keys=True), "K": k, "unit": unit.unit_id,
                    "cluster": unit.cluster, "kind": unit.kind, "seed": seed, "evaluations": r.evaluations,
                    "seconds": round(r.seconds, 4), "best_stations": best, "m_star": unit.m_star,
                    "gap": None if best is None else best - unit.m_star,
                    "success": int(best is not None and best <= unit.m_star),
                })
    return rows


def run_stage(stage: str, units: list[Unit], configs_by_k: dict[int, list[tuple[str, dict]]],
              seeds: tuple[int, ...], workers: int) -> list[dict]:
    """configs_by_k: K -> [(метод, параметры)]."""
    by_cfg: dict[tuple[str, str], tuple[str, dict, list[int]]] = {}
    for k, cfgs in configs_by_k.items():
        for method, params in cfgs:
            by_cfg.setdefault((method, json.dumps(params, sort_keys=True)), (method, params, []))[2].append(k)
    jobs = [{"stage": stage, "unit": u, "configs": [(m, p)], "seeds": seeds, "ks": sorted(ks)}
            for u in units for m, p, ks in by_cfg.values()]
    jobs.sort(key=lambda j: -j["unit"].n_tasks)
    rows: list[dict] = []
    if workers <= 1:
        for job in jobs:
            rows += _job(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(_job, jobs, chunksize=8):
                rows += part
    return rows


def aggregate(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    """Показатель по группам (ключи группировки), усреднение по кластерам: единицы и seed-ы внутри кластера."""
    groups: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[tuple(r[k] for k in keys)][r["cluster"]].append(r)
    out = []
    for key, clusters in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        succ = fmean(fmean(x["success"] for x in rs) for rs in clusters.values())
        gap = fmean(fmean(x["gap"] for x in rs if x["gap"] is not None) for rs in clusters.values())
        rel = fmean(fmean(x["gap"] / x["m_star"] for x in rs if x["gap"] is not None) for rs in clusters.values())
        out.append({**dict(zip(keys, key, strict=True)), "clusters": len(clusters),
                    "runs": sum(len(v) for v in clusters.values()), "success": round(succ, 4),
                    "mean_gap": round(gap, 4), "mean_rel_gap": round(rel, 4),
                    "mean_seconds": round(fmean(x["seconds"] for rs in clusters.values() for x in rs), 4)})
    return out


def _better(a: dict, b: dict | None) -> bool:
    return b is None or (a["success"], -a["mean_gap"]) > (b["success"], -b["mean_gap"])


def select_best(tune_summary: list[dict]) -> dict[tuple[str, int], dict]:
    best: dict[tuple[str, int], dict] = {}
    for r in tune_summary:
        key = (r["method"], r["K"])
        if _better(r, best.get(key)):
            best[key] = r
    return best


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=datetime.date.today().isoformat())
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS))
    ap.add_argument("--out", type=Path, default=OUT_BASE)
    ap.add_argument("--methods", nargs="+", default=list(METHOD_NAMES), choices=list(METHOD_NAMES))
    a = ap.parse_args(argv)
    out = a.out / a.date
    if out.exists():
        print(f"каталог {out} уже существует: не перезаписываю", file=sys.stderr)
        return 1
    tune = list_units(("tune",))
    val = list_units(("validation",))
    ks = tuple(sorted(a.ks))
    print(f"tune: {len(tune)} единиц, validation: {len(val)}, K = {ks}", flush=True)
    all_cfgs = {k: [(m, p) for m in a.methods for p in GRIDS[m]] for k in ks}
    tune_rows = run_stage("tune", tune, all_cfgs, TUNE_SEEDS, a.workers)
    tune_sum = aggregate(tune_rows, ("method", "config", "K"))
    best = select_best(tune_sum)
    sel_cfgs = {k: [] for k in ks}
    selected: dict[str, dict] = {}
    params_of = {(r["method"], r["config"]): json.loads(r["params"]) for r in tune_rows}
    for (method, k), row in sorted(best.items()):
        sel_cfgs[k].append((method, params_of[(method, row["config"])]))
        selected.setdefault(method, {})[str(k)] = {"config": row["config"],
                                                    "params": params_of[(method, row["config"])],
                                                    "tune_success": row["success"], "tune_mean_gap": row["mean_gap"]}
    val_rows = run_stage("validation", val, sel_cfgs, VALIDATION_SEEDS, a.workers)
    val_sum = aggregate(val_rows, ("method", "config", "K"))
    for r in val_sum:
        selected[r["method"]][str(r["K"])].update({"validation_success": r["success"],
                                                   "validation_mean_gap": r["mean_gap"],
                                                   "validation_mean_rel_gap": r["mean_rel_gap"]})
    best_by_k = {}
    for k in ks:
        cands = [(m, v[str(k)]) for m, v in selected.items() if str(k) in v]
        m, v = max(cands, key=lambda mv: (mv[1]["validation_success"], -mv[1]["validation_mean_gap"]))
        best_by_k[str(k)] = {"method": m, "config": v["config"], "validation_success": v["validation_success"],
                             "validation_mean_gap": v["validation_mean_gap"]}
    write_csv(out / "results.csv", tune_rows + val_rows)
    write_csv(out / "summary.csv", [{"stage": "tune", **r} for r in tune_sum] + [{"stage": "validation", **r} for r in val_sum])
    doc = {"date": a.date, "ks": list(ks), "tune_seeds": list(TUNE_SEEDS), "validation_seeds": list(VALIDATION_SEEDS),
           "grids": GRIDS, "selected": selected, "best_simple_method_by_k": best_by_k,
           "units": {"tune": len(tune), "validation": len(val)}}
    (out / "selected.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(_report(doc, tune_sum, val_sum), encoding="utf-8")
    print(f"готово: {out}")
    return 0


def _report(doc: dict, tune_sum: list[dict], val_sum: list[dict]) -> str:
    lines = [f"# Простые методы B: настройка на tune, проверка на validation ({doc['date']})", "",
             "Показатель: доля единиц с m = m* (усреднение по кластерам), затем средний разрыв в станциях. "
             f"Единиц: tune {doc['units']['tune']}, validation {doc['units']['validation']}. "
             f"Seed-ы: tune {doc['tune_seeds']}, validation {doc['validation_seeds']}.", "",
             "| метод | K | конфигурация | tune: доля | tune: разрыв | validation: доля | validation: разрыв |",
             "|---|---|---|---|---|---|---|"]
    for method, per_k in doc["selected"].items():
        for k, v in sorted(per_k.items(), key=lambda kv: int(kv[0])):
            lines.append(f"| {method} | {k} | `{v['config'].split(':', 1)[1]}` | {v['tune_success']:.3f} | "
                         f"{v['tune_mean_gap']:.3f} | {v['validation_success']:.3f} | {v['validation_mean_gap']:.3f} |")
    lines += ["", "Лучший простой метод по validation (кандидат для H3):", ""]
    for k, v in doc["best_simple_method_by_k"].items():
        lines.append(f"- K = {k}: {v['method']}, доля {v['validation_success']:.3f}, разрыв {v['validation_mean_gap']:.3f}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
