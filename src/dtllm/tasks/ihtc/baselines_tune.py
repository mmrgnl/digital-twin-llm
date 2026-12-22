"""Настройка простых методов C на tune, выбор лучшего простого метода на validation (K = 30).

    .venv/bin/python -m dtllm.tasks.ihtc.baselines_tune [--date ГГГГ-ММ-ДД] [--workers 4]

Показатель: относительный разрыв (стоимость - оптимум) / оптимум, усечённый сверху на 100%,
среднее по seed-ам внутри задачи, затем по задачам. Конфигурация метода выбирается по tune, лучший
метод по validation (другие seed-ы). Test не читается. Возобновляемо: строки каждой задачи пишутся в
<out>/units/. Результат: selected.json, report.md, results.csv.
"""

import argparse
import csv
import datetime
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import fmean

from .paths import BASELINES_TUNE_DIR
from .search import GRIDS, METHOD_NAMES, run_method
from .units import Unit, list_units

K = 30
TUNE_SEEDS = (0, 1, 2)
VALIDATION_SEEDS = (1000, 1001, 1002)


def config_id(params: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(params.items())) or "-"


def rel_gap(cost: int, optimum: int) -> float:
    return min(1.0, (cost - optimum) / optimum)


def run_unit(unit: Unit, stage: str, configs: list[tuple[str, dict]], seeds: tuple[int, ...],
             budget: int = K) -> list[dict]:
    instance, start, cache, rows = unit.load(), unit.start(), {}, []
    for method, params in configs:
        for seed in seeds:
            r = run_method(instance, method, budget, seed=seed, params=params, key=unit.unit_id, start=start,
                           cache=cache)
            if r.best_cost < unit.optimum:
                raise RuntimeError(f"{unit.unit_id}: стоимость {r.best_cost} ниже доказанного оптимума")
            rows.append({"stage": stage, "unit": unit.unit_id, "hard": int(unit.hard), "method": method,
                         "config": config_id(params), "seed": seed, "evaluations": r.evaluations,
                         "best_cost": r.best_cost, "start_cost": r.start_cost, "optimum": unit.optimum,
                         "gap": round(rel_gap(r.best_cost, unit.optimum), 6), "unproven": r.unproven,
                         "seconds": round(r.seconds, 3)})
    return rows


def aggregate(rows: list[dict]) -> dict[tuple[str, str], dict]:
    """(метод, конфигурация) -> средний разрыв по задачам (внутри задачи по seed-ам) и сопутствующее."""
    groups: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["method"], r["config"]][r["unit"]].append(r)
    out = {}
    for key, units in groups.items():
        def mean(field, items=units.values()):
            return fmean(fmean(field(x) for x in rs) for rs in items)

        hard = [rs for rs in units.values() if rs[0]["hard"]]
        out[key] = {"units": len(units), "mean_gap": mean(lambda x: x["gap"]),
                    "mean_gap_hard": mean(lambda x: x["gap"], hard) if hard else None,
                    "share_le5": mean(lambda x: x["gap"] <= 0.05), "optimal": mean(lambda x: x["gap"] == 0),
                    "evaluations": mean(lambda x: x["evaluations"]), "seconds": mean(lambda x: x["seconds"])}
    return out


def select_best(summary: dict) -> dict[str, str]:
    """Метод -> конфигурация с наименьшим средним разрывом (при равенстве больше доля <= 5%)."""
    best: dict = {}
    for (method, config), row in sorted(summary.items()):
        score = (row["mean_gap"], -row["share_le5"])
        if method not in best or score < best[method][0]:
            best[method] = (score, config)
    return {method: config for method, (_, config) in best.items()}


def run_stage(stage: str, units: list[Unit], configs: list[tuple[str, dict]], seeds: tuple[int, ...],
              workers: int, out: Path, budget: int = K) -> list[dict]:
    (out / "units").mkdir(parents=True, exist_ok=True)
    todo = [u for u in units if not (out / "units" / f"{stage}_{u.unit_id}.json").exists()]
    started = time.time()

    def save(unit, rows):
        (out / "units" / f"{stage}_{unit.unit_id}.json").write_text(json.dumps(rows), encoding="utf-8")

    if workers <= 1:
        for u in todo:
            save(u, run_unit(u, stage, configs, seeds, budget))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_unit, u, stage, configs, seeds, budget): u for u in todo}
            for i, future in enumerate(as_completed(futures), 1):
                save(futures[future], future.result())
                print(f"[{time.time() - started:5.0f}s] {stage}: {i} из {len(todo)}", flush=True)
    return [r for u in units
            for r in json.loads((out / "units" / f"{stage}_{u.unit_id}.json").read_text(encoding="utf-8"))]


def _report(doc: dict) -> str:
    lines = [f"# Простые методы C: настройка на tune, проверка на validation ({doc['date']}, K = {doc['K']})", "",
             "Средний относительный разрыв (усечён на 100%); меньше лучше. "
             f"Задач: tune {doc['units']['tune']}, validation {doc['units']['validation']}. "
             f"Общий старт: tune {doc['start_gap']['tune']:.3f}, validation {doc['start_gap']['validation']:.3f}.", "",
             "| метод | конфигурация | tune | validation | validation: трудные | validation: доля <= 5% | оценок |",
             "|---|---|---|---|---|---|---|"]
    for method, v in sorted(doc["selected"].items(), key=lambda kv: kv[1]["validation"]["mean_gap"]):
        val = v["validation"]
        hard = "-" if val["mean_gap_hard"] is None else f"{val['mean_gap_hard']:.3f}"
        lines.append(f"| {method} | `{v['config']}` | {v['tune']['mean_gap']:.3f} | {val['mean_gap']:.3f} | {hard} | "
                     f"{val['share_le5']:.3f} | {val['evaluations']:.1f} |")
    lines += ["", f"Лучший простой метод по validation (для H3): {doc['best_method']}.", "", "Все конфигурации на tune:",
              "", "| метод | конфигурация | разрыв | доля <= 5% |", "|---|---|---|---|"]
    lines += [f"| {r['method']} | `{r['config']}` | {r['mean_gap']:.3f} | {r['share_le5']:.3f} |" for r in doc["tune_all"]]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=datetime.date.today().isoformat())
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=BASELINES_TUNE_DIR)
    a = ap.parse_args(argv)
    out = a.out / f"{a.date}_k{K}"
    if (out / "selected.json").exists():
        print(f"{out}/selected.json уже есть: не перезаписываю", file=sys.stderr)
        return 1
    tune, val = list_units(("tune",)), list_units(("validation",))
    configs = [(m, p) for m in METHOD_NAMES for p in GRIDS[m]]
    tune_rows = run_stage("tune", tune, configs, TUNE_SEEDS, a.workers, out)
    tune_sum = aggregate(tune_rows)
    best = select_best(tune_sum)
    params = {(m, config_id(p)): p for m, p in configs}
    val_rows = run_stage("validation", val, [(m, params[m, c]) for m, c in sorted(best.items())],
                         VALIDATION_SEEDS, a.workers, out)
    val_sum = aggregate(val_rows)
    selected = {m: {"config": c, "params": params[m, c], "tune": tune_sum[m, c], "validation": val_sum[m, c]}
                for m, c in best.items()}
    doc = {"date": a.date, "K": K, "tune_seeds": list(TUNE_SEEDS), "validation_seeds": list(VALIDATION_SEEDS),
           "grids": GRIDS, "units": {"tune": len(tune), "validation": len(val)},
           "start_gap": {"tune": fmean(rel_gap(u.start_cost, u.optimum) for u in tune),
                         "validation": fmean(rel_gap(u.start_cost, u.optimum) for u in val)},
           "selected": selected,
           "best_method": min(selected, key=lambda m: selected[m]["validation"]["mean_gap"]),
           "tune_all": [{"method": m, "config": c, **row} for (m, c), row in sorted(tune_sum.items())]}
    with (out / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(tune_rows[0]))
        writer.writeheader()
        writer.writerows(tune_rows + val_rows)
    (out / "selected.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(_report(doc), encoding="utf-8")
    print(f"готово: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
