"""Запуск простых методов C по плану прогона (те же единицы, общий старт и K, что у агентов).

    .venv/bin/python -m dtllm.tasks.ihtc.runs.baselines experiments/ihtc/<план>.yaml --run-id ID \\
        --tune-dir derived/experiments/ihtc/baselines_tune/<дата>_k30 [--workers N]

Параметры метода берутся из `selected.json` настройки для того же K (другой K или отсутствующий метод: ошибка);
без `--tune-dir` значения по умолчанию (для test запрещено). Повторы это seed-ы. Записи: `baseline_records.jsonl` (формат как у
агентов), лучший по validation метод: `baselines_meta.json` (компаратор H3 по умолчанию). У test всё в закрытой
папке, в derived/ только число записей. Простые методы не платят за повтор уже оценённого плана, агент платит:
сравнение для агента консервативно.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dtllm.tasks.ihtc.search import run_method

from .collect import score
from .plan import Plan, PlanError, RunDirs, check_run_id, load_plan
from .prepare import expand_elements
from .units import RunContext


def load_selected(tune_dir: Path) -> dict:
    return json.loads((Path(tune_dir) / "selected.json").read_text(encoding="utf-8"))


def tuned_params(tune_dir: Path | None, method: str, k: int) -> dict:
    if tune_dir is None:
        return {}
    doc = load_selected(tune_dir)
    if doc.get("K") != k or method not in doc["selected"]:
        raise PlanError(f"в {Path(tune_dir) / 'selected.json'} нет настроек метода {method} для K = {k} "
                        f"(настроено K = {doc.get('K')}, методы {sorted(doc['selected'])}).")
    return dict(doc["selected"][method]["params"])


def check_prepared(dirs: RunDirs, plan: Plan, run_id: str) -> None:
    manifest = dirs.public / "episodes.json"
    if not manifest.exists():
        raise PlanError(f"прогон {run_id} не подготовлен (нет {manifest}): сначала runs.prepare.")
    if json.loads(manifest.read_text(encoding="utf-8")).get("plan_sha256") != plan.sha256:
        raise PlanError(f"план не тот, по которому подготовлен прогон {run_id} (plan_sha256 не совпадает).")
    if dirs.private is not None and not dirs.private.is_dir():
        raise PlanError("нет каталога прогона в закрытой папке C (проверьте DTLLM_CLOSED_DIR_C).")


def _job(job: dict) -> list[dict]:
    unit = job["unit"]
    inst, start, cache, rows = unit.load(), unit.start(), {}, []
    for method in job["methods"]:
        for repeat, seed in enumerate(job["seeds"]):
            r = run_method(inst, method, job["k"], seed=seed, params=job["params"][method], key=unit.unit_id,
                           start=start, cache=cache)
            rows.append({
                "cluster": unit.cluster, "unit": unit.unit_id, "method": method, "repeat": repeat, "seed": seed,
                "k": job["k"], "cost": r.best_cost, "valid": True, "evaluations_used": r.evaluations,
                "unproven": r.unproven, "params": r.params, "seconds": round(r.seconds, 3), "hard": unit.hard,
                **{f"s_{key}": v for key, v in score(r.best_cost, unit.optimum).items()},
            })
    return rows


def run_baselines(plan: Plan, run_id: str, *, ctx: RunContext | None = None, tune_dir: Path | None = None,
                  workers: int = 1) -> list[dict]:
    ctx = (ctx or RunContext.default()).for_wave(plan.wave)
    check_run_id(run_id)
    dirs = RunDirs.of(ctx, run_id, plan.is_test)
    check_prepared(dirs, plan, run_id)
    elements = [e for e in expand_elements(plan, ctx) if e.item.baseline_methods]
    if not elements:
        raise PlanError("в плане нет раздела baselines.")
    target = dirs.data / "baseline_records.jsonl"
    if target.exists():
        raise PlanError(f"{target.name} уже существует: прогон простых методов не перезаписывается.")
    if plan.is_test and tune_dir is None:
        raise PlanError("для test нужен --tune-dir: без него взялись бы ненастроенные параметры методов.")
    jobs = [{"unit": e.unit, "methods": list(e.item.baseline_methods), "seeds": list(e.item.baseline_seeds),
             "k": e.item.budget_k,
             "params": {m: tuned_params(tune_dir, m, e.item.budget_k) for m in e.item.baseline_methods}}
            for e in elements]
    jobs.sort(key=lambda j: -j["unit"].n_patients)
    rows: list[dict] = []
    if workers <= 1:
        for job in jobs:
            rows += _job(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(_job, jobs):
                rows += part
    rows.sort(key=lambda r: (r["unit"], r["method"], r["repeat"]))
    with target.open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"tune_dir": None, "best_method": None}
    if tune_dir is not None:
        meta = {"tune_dir": str(tune_dir), "best_method": load_selected(tune_dir).get("best_method"),
                "selected_sha256": hashlib.sha256((Path(tune_dir) / "selected.json").read_bytes()).hexdigest()}
    (dirs.data / "baselines_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if plan.is_test:
        target.chmod(0o600)
        (dirs.public / "baselines_test.json").write_text(
            json.dumps({"run_id": run_id, "records": len(rows),
                        "note": "записи простых методов на test лежат только в закрытой папке"}, ensure_ascii=False) + "\n",
            encoding="utf-8")
    return rows


def main(argv: list[str] | None = None, ctx: RunContext | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--tune-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    ctx = ctx or RunContext.default()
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
