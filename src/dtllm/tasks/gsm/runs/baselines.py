"""Запуск простых методов по плану прогона (те же единицы, модели оценки и K, что у агентов).

    .venv/bin/python -m dtllm.tasks.gsm.runs.baselines experiments/gsm/<план>.yaml --run-id ID \\
        [--tune-dir derived/experiments/gsm/baselines_tune/<дата>] [--workers N]

Для каждого пункта плана с разделом `baselines` и каждой единицы запускает методы в моделях оценки
(`auto`: moncayo, и corrected у h2_selected), повторы = seed-ы. Параметры: настроенные для данного K из
`selected.json` (`--tune-dir`; нет настроек для K плана: явная ошибка), без `--tune-dir` значения по умолчанию. Записи в формате
RunRecord пишутся в `baseline_records.jsonl` (у test в закрытую папку, в `derived/` только число записей).
`moncayo_polish` помечен как привилегированный (получает решение уровня Moncayo).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dtllm.tasks.gsm.search import PRIVILEGED, STOCHASTIC, make_params, run_method
from dtllm.tasks.gsm.split.layout import Layout

from .plan import Plan, PlanError, RunDirs, check_run_id, load_plan
from .prepare import eval_models_of, expand_elements
from .scoring import score
from .units import split_yaml_for_wave, UnitRef


def tuned_params(tune_dir: Path | None, method: str, k: int) -> dict:
    """Настройки метода для бюджета K из `selected.json`; без `--tune-dir` значения по умолчанию.

    Если настройки для данного K нет (K не настраивался), это ошибка: подставлять параметры другого K нельзя.
    """
    if tune_dir is None:
        return {}
    selected = json.loads((Path(tune_dir) / "selected.json").read_text(encoding="utf-8"))
    by_k = selected["tuned_params"].get(str(k))
    if by_k is None:
        raise PlanError(f"в {Path(tune_dir) / 'selected.json'} нет настроек простых методов для K = {k} "
                        f"(настроены K = {sorted(int(x) for x in selected['tuned_params'])}): запустите "
                        f"`dtllm.tasks.gsm.baselines_tune --ks {k}` на tune и укажите этот каталог в --tune-dir.")
    if method not in by_k:
        raise PlanError(f"в selected.json для K = {k} нет настроек метода {method}.")
    return dict(by_k[method])


def _job(job: dict) -> list[dict]:
    ref: UnitRef = job["ref"]
    chain = ref.unit.load_chain()
    rows = []
    for method in job["methods"]:
        params = make_params(method, job["params"][method])
        seeds = job["seeds"] if method in STOCHASTIC else job["seeds"][:1]
        for repeat, seed in enumerate(seeds):
            r = run_method(chain, method, job["k"], model=job["eval_model"], seed=seed, params=params,
                           warm=ref.level_solution if method in PRIVILEGED else None)
            rows.append({
                "cluster": ref.unit.cluster, "unit": ref.unit.unit_id, "method": method, "repeat": repeat,
                "eval_model": job["eval_model"], "cost": r.best_cost, "finished": True, "parse_errors": 0,
                "seed": seed, "k": job["k"], "evaluations_used": r.evaluations, "privileged": method in PRIVILEGED,
                "params": r.params, "version": r.version, "seconds": round(r.seconds, 4), "valid": True,
                "solution": r.best_solution,
                **{f"s_{key}": v for key, v in score(r.best_cost, ref, job["eval_model"]).items() if key != "cost"},
            })
    return rows


def run_baselines(plan: Plan, run_id: str, *, layout: Layout | None = None, tune_dir: Path | None = None,
                  workers: int = 1, split_yaml: Path | None = None) -> list[dict]:
    layout = layout or Layout.for_wave(plan.wave)
    split_yaml = split_yaml or split_yaml_for_wave(plan.wave)
    check_run_id(run_id)
    dirs = RunDirs.of(layout, run_id, plan.is_test)
    elements = [e for e in expand_elements(plan, layout, split_yaml) if e.item.baseline_methods]
    if not elements:
        raise PlanError("в плане нет раздела baselines.")
    target = dirs.data / "baseline_records.jsonl"
    if target.exists():
        raise PlanError(f"{target.name} уже существует: прогон простых методов не перезаписывается.")
    jobs = []
    for el in elements:
        item = el.item
        params = {m: tuned_params(tune_dir, m, item.budget_k) for m in item.baseline_methods}
        for model in eval_models_of(item, el.ref):
            jobs.append({"ref": el.ref, "eval_model": model, "methods": list(item.baseline_methods),
                         "seeds": list(item.baseline_seeds), "k": item.budget_k, "params": params})
    dirs.public.mkdir(parents=True, exist_ok=True)   # настройки для K проверены выше: каталоги создаём после
    dirs.data.mkdir(parents=True, exist_ok=True)
    jobs.sort(key=lambda j: -len(j["ref"].level_solution["S"]))
    rows: list[dict] = []
    if workers <= 1:
        for job in jobs:
            rows += _job(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(_job, jobs, chunksize=2):
                rows += part
    rows.sort(key=lambda r: (r["unit"], r["method"], r["eval_model"], r["repeat"]))
    with target.open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if plan.is_test:
        (dirs.public / "baselines_test.json").write_text(
            json.dumps({"run_id": run_id, "records": len(rows),
                        "note": "записи простых методов на test лежат только в закрытой папке"}, ensure_ascii=False) + "\n",
            encoding="utf-8")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--tune-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    try:
        plan = load_plan(args.plan)
        rows = run_baselines(plan, args.run_id, tune_dir=args.tune_dir, workers=args.workers)
    except (PlanError, OSError, ValueError, KeyError) as exc:
        print(f"baselines: {exc}", file=sys.stderr)
        return 1
    if plan.is_test:
        print(f"test: записано {len(rows)} записей в закрытую папку (стоимости не печатаются).")
    else:
        print(f"записано {len(rows)} записей: {RunDirs.of(Layout.default(), args.run_id, False).data / 'baseline_records.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
