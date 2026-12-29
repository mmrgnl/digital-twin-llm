"""Запуск простых методов B по плану прогона (те же единицы и K, что у агентов).

    .venv/bin/python -m dtllm.tasks.salbp.runs.baselines experiments/salbp/<план>.yaml --run-id ID \\
        [--tune-dir derived/experiments/salbp/baselines_tune/<дата>] [--workers N]

Для каждого пункта плана с разделом `baselines` и каждой единицы запускает методы с бюджетом K пункта; повторы =
seed-ы (детерминированный `priority_rules` один раз). Параметры: настроенные для данного K из `selected.json`
(`--tune-dir`); если настроек для K или метода нет, явная `PlanError`; без `--tune-dir` значения по умолчанию.
Настройка для K = 30: `baselines_tune --ks 30 --date ГГГГ-ММ-ДД_k30`.
Записи пишутся в `baseline_records.jsonl` (формат как у агентов; у test в закрытую папку, в `derived/` только число
записей). Простые методы платят только за различные решения (кэш), агент за каждый вызов: база завышена
(`docs/family_B.md`, раздел 11).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dtllm.tasks.salbp.search import STOCHASTIC, make_params, run_method

from .collect import score
from .plan import Plan, PlanError, RunDirs, check_run_id, load_plan
from .prepare import expand_elements
from .units import RunContext, RunUnit


def tuned_params(tune_dir: Path | None, method: str, k: int) -> dict:
    """Настройки метода для бюджета K из `selected.json`; без `--tune-dir` значения по умолчанию.

    Нет настроек для данного K или метода: ошибка (параметры другого K молча не подставляются).
    """
    if tune_dir is None:
        return {}
    selected = json.loads((Path(tune_dir) / "selected.json").read_text(encoding="utf-8"))
    per_method = selected["selected"].get(method)
    if per_method is None or str(k) not in per_method:
        have = sorted(int(x) for x in {k2 for v in selected["selected"].values() for k2 in v})
        raise PlanError(f"в {Path(tune_dir) / 'selected.json'} нет настроек метода {method} для K = {k} "
                        f"(настроены K = {have}): запустите `dtllm.tasks.salbp.baselines_tune --ks {k}` на tune "
                        f"и укажите этот каталог в --tune-dir.")
    return dict(per_method[str(k)]["params"])


def check_prepared(dirs: RunDirs, plan: Plan, run_id: str) -> None:
    """Простые методы считаются только для прогона, подготовленного `prepare` по тому же плану: опечатка в
    `--run-id` или другой план не должны молча создавать новый (в том числе закрытый) каталог."""
    manifest = dirs.public / "episodes.json"
    if not manifest.exists():
        raise PlanError(f"прогон {run_id} не подготовлен (нет {manifest}): сначала runs.prepare.")
    head = json.loads(manifest.read_text(encoding="utf-8"))
    if head.get("plan_sha256") != plan.sha256:
        raise PlanError(f"план не тот, по которому подготовлен прогон {run_id} (plan_sha256 не совпадает).")
    if dirs.private is not None and not dirs.private.is_dir():
        raise PlanError(f"нет каталога прогона в закрытой папке B (проверьте DTLLM_CLOSED_DIR_B): {dirs.private}")


def _job(job: dict) -> list[dict]:
    unit: RunUnit = job["unit"]
    inst = unit.load()
    rows = []
    for method in job["methods"]:
        params = make_params(method, job["params"][method])
        seeds = job["seeds"] if method in STOCHASTIC else job["seeds"][:1]
        for repeat, seed in enumerate(seeds):
            r = run_method(inst, method, job["k"], seed=seed, params=params)
            rows.append({
                "cluster": unit.cluster, "unit": unit.unit_id, "method": method, "repeat": repeat,
                "cost": r.best_stations, "finished": True, "parse_errors": 0, "seed": seed, "k": job["k"],
                "evaluations_used": r.evaluations, "params": r.params, "version": r.version,
                "seconds": round(r.seconds, 4), "valid": True, "kind": unit.kind, "hard": unit.hard,
                "filter_passed": unit.filter_passed,
                "solution": None if r.best_assignment is None else {str(v): s for v, s in sorted(r.best_assignment.items())},
                **{f"s_{key}": v for key, v in score(r.best_stations, unit.m_star).items()},
            })
    return rows


def run_baselines(plan: Plan, run_id: str, *, ctx: RunContext | None = None, tune_dir: Path | None = None,
                  workers: int = 1) -> list[dict]:
    ctx = ctx or RunContext.default()
    check_run_id(run_id)
    dirs = RunDirs.of(ctx, run_id, plan.is_test)
    elements = [e for e in expand_elements(plan, ctx) if e.item.baseline_methods]
    if not elements:
        raise PlanError("в плане нет раздела baselines.")
    target = dirs.data / "baseline_records.jsonl"
    if target.exists():
        raise PlanError(f"{target.name} уже существует: прогон простых методов не перезаписывается.")
    jobs = []
    for el in elements:
        item = el.item
        params = {m: tuned_params(tune_dir, m, item.budget_k) for m in item.baseline_methods}
        jobs.append({"unit": el.unit, "methods": list(item.baseline_methods), "seeds": list(item.baseline_seeds),
                     "k": item.budget_k, "params": params})
    check_prepared(dirs, plan, run_id)
    dirs.public.mkdir(parents=True, exist_ok=True)   # настройки для K проверены выше: каталоги создаём после
    dirs.data.mkdir(parents=True, exist_ok=True)
    if plan.is_test:
        dirs.data.chmod(0o700)
    jobs.sort(key=lambda j: -j["unit"].n_tasks)
    rows: list[dict] = []
    if workers <= 1:
        for job in jobs:
            rows += _job(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(_job, jobs, chunksize=2):
                rows += part
    rows.sort(key=lambda r: (r["unit"], r["method"], r["repeat"]))
    with target.open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if plan.is_test:
        target.chmod(0o600)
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
    ctx = RunContext.default()
    try:
        plan = load_plan(args.plan)
        rows = run_baselines(plan, args.run_id, ctx=ctx, tune_dir=args.tune_dir, workers=args.workers)
    except (PlanError, OSError, ValueError, KeyError) as exc:
        print(f"baselines: {exc}", file=sys.stderr)
        return 1
    if plan.is_test:
        print(f"test: записано {len(rows)} записей в закрытую папку (стоимости не печатаются).")
    else:
        print(f"записано {len(rows)} записей: {RunDirs.of(ctx, args.run_id, False).data / 'baseline_records.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
