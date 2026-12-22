"""Сбор результатов прогона агентов C: журналы сервера -> записи.

    .venv/bin/python -m dtllm.tasks.ihtc.runs.collect --run-id ID [--audit audit.json]

Решение эпизода: сданное; иначе лучшее допустимое из старта и оценённых (как `best_id` сервера и простые методы,
при равенстве остаётся старт). `start_fallback`: сдачи нет и допустимых оценённых нет (агент ничего не оценил или
все оценки недопустимы). Эпизод без единого вызова сервера при имеющемся транскрипте (отказ модели) не
перезапускается, считается как старт и помечается `no_call`. Если в отчёте аудита есть эпизоды без транскрипта
(сбой запуска, их нужно перезапустить), сбор отказывает; после трёх попыток `--allow-missing-transcripts`. Стоимость
итогового плана пересчитывается независимо от журнала: `model.nursing.evaluate_plan` по решениям о пациентах и
`model.evaluate` по решению журнала; расхождения считаются в `score_mismatch`.

Запись (`records.jsonl`, строка на эпизод): `cluster` = `unit` = задача, `method` (`agent_V3_<модель>`), `cost`,
`s_ref` (оптимум), `s_gap` = min(1, (cost - оптимум) / оптимум), `s_h1_success` (разрыв не больше 5%),
`used_start`, `start_fallback`, `no_call`, `evaluations_used`, `feasible_evaluations`, `best_at` (номер оценки,
давшей последнее улучшение относительно старта и прежних; 0, если улучшений не было), `evals_after_best`,
`unused_evaluations`, `violation_kinds`, `audit_category` (`data_access` недействителен). У test записи и сводка
лежат в закрытой папке, в derived/ только `summary_test.json` с числом эпизодов.

Каркас c2: пакет `evaluate_batch` даёт в журнале по записи на кандидата (поля те же, что у `evaluate`), поэтому
расчёт итога общий; `calls` считает пакет одним вызовом. `batch_calls` это число вызовов `evaluate_batch`,
`rejected_submits` это число отклонённых сдач (минимум оценок); отклонённая сдача не считается в `parse_errors`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean

from dtllm.tasks.gsm.runs.collect import audit_categories
from dtllm.tasks.ihtc.model.evaluate import evaluate
from dtllm.tasks.ihtc.model.nursing import evaluate_plan
from dtllm.tasks.ihtc.model.solution import Solution
from dtllm.tasks.ihtc.units import Unit

from . import VARIANT
from .plan import RunDirs
from .units import RunContext, list_run_units

BUDGET_ERROR = "бюджет исчерпан"
START_ID = "start"
H1_PERCENT = 5


def rel_gap(cost: int | None, optimum: int) -> float:
    """Относительный разрыв, усечённый на 100%; нет допустимого решения = 100%."""
    return 1.0 if cost is None else min(1.0, (cost - optimum) / optimum)


def within(cost: int | None, optimum: int, percent: int = H1_PERCENT) -> bool:
    """Разрыв не больше percent процентов (в целых числах, без погрешности деления)."""
    return cost is not None and 100 * (cost - optimum) <= percent * optimum


def score(cost: int | None, optimum: int) -> dict:
    if cost is not None and cost < optimum:
        raise ValueError("стоимость ниже доказанного оптимума: проверьте эталоны и оценщик")
    return {"ref": optimum, "gap": rel_gap(cost, optimum), "h1_success": int(within(cost, optimum)),
            "optimal": int(cost == optimum)}


def read_journal(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def agent_label(agent_model: str) -> str:
    return f"agent_{VARIANT}_{agent_model}"


def episode_outcome(records: list[dict], inst, start: dict) -> dict:
    """Итог эпизода по журналу сервера; `start` это решения общего старта по пациентам."""
    calls = [r for r in records if r.get("event") == "call"]
    end = next((r for r in reversed(records) if r.get("event") == "episode_end"), None)
    charged = [r for r in calls if r.get("charged")]
    start_cost = evaluate_plan(inst, start).evaluation.total_cost
    solutions = {START_ID: Solution.from_json(inst, {"patients": Solution(start).to_json(inst)["patients"]})}
    costs: dict[str, int | None] = {START_ID: start_cost}
    evaluated: list[tuple[int, str]] = []   # (номер оценки, id)
    mismatches = 0
    best_at, running = 0, start_cost
    kinds: dict[str, int] = {}
    for n, r in enumerate(charged, 1):
        sid = r.get("solution_id")
        if not sid or r.get("is_error"):
            continue
        sol = Solution.from_json(inst, r["solution"])
        res = evaluate(inst, sol)
        cost = res.total_cost if res.feasible else None
        solutions[sid], costs[sid] = sol, cost
        evaluated.append((n, sid))
        mismatches += r.get("internal_cost") != cost
        if cost is None:
            for kind, count in res.violations.items():
                if count:
                    kinds[kind] = kinds.get(kind, 0) + count
        elif cost < running:
            running, best_at = cost, n
    submitted = end.get("submitted") if end else None
    feasible = [(costs[sid], n, sid) for n, sid in evaluated if costs[sid] is not None]
    fallback = False
    if submitted:
        chosen = submitted
    else:
        chosen = min([(start_cost, 0, START_ID), *feasible])[2]
        fallback = not feasible
    final = evaluate_plan(inst, solutions[chosen].patients)
    cost = final.evaluation.total_cost if final.evaluation.feasible else None
    mismatches += cost != costs[chosen]
    logged_start = next((r for r in records if r.get("event") == "episode_start"), None)
    if logged_start and logged_start["start"].get("internal_cost") != start_cost:
        mismatches += 1
    used = len(charged)
    batches = [r.get("batch") for r in calls if r.get("tool") == "evaluate_batch" and r.get("batch") is not None]
    rejected = sum(bool(r.get("rejected_submit")) for r in calls)
    return {
        "cost": cost, "chosen": chosen, "solution": solutions[chosen].to_json(inst)["patients"],
        "finished": bool(submitted), "used_start": chosen == START_ID, "start_fallback": fallback,
        "no_call": not calls, "calls": len(calls) - len(batches) + len(set(batches)), "evaluations_used": used,
        "batch_calls": len(set(batches)), "rejected_submits": rejected,
        "feasible_evaluations": len(feasible), "best_at": best_at, "evals_after_best": used - best_at,
        "parse_errors": sum(1 for r in calls if r.get("is_error") and not r.get("rejected_submit")
                            and (r.get("result") or {}).get("error") != BUDGET_ERROR),
        "violation_kinds": kinds, "score_mismatch": mismatches,
        "reason": end.get("reason") if end else "no_episode_end", "has_end": end is not None,
    }


def load_audit(dirs: RunDirs, name: str = "audit.json") -> dict:
    path = dirs.public / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def read_manifest(ctx: RunContext, run_id: str) -> tuple[dict, RunDirs, list[dict]]:
    head = json.loads((ctx.run_dir(run_id) / "episodes.json").read_text(encoding="utf-8"))
    dirs = RunDirs.of(ctx.for_wave(head.get("wave", "v1")), run_id, bool(head.get("test")))
    episodes = (json.loads((dirs.private / "episodes_private.json").read_text(encoding="utf-8"))["episodes"]
                if head.get("test") else head["episodes"])
    return head, dirs, episodes


def collect(run_id: str, *, ctx: RunContext | None = None, audit_name: str = "audit.json",
            allow_missing_transcripts: bool = False) -> dict:
    ctx = ctx or RunContext.default()
    head, dirs, episodes = read_manifest(ctx, run_id)
    ctx = ctx.for_wave(head.get("wave", "v1"))
    is_test = bool(head.get("test"))
    report = load_audit(dirs, audit_name)
    if is_test and not report:
        raise ValueError(f"нет отчёта аудита {audit_name}: для test сначала runs.audit.")
    missing = report.get("episodes_without_transcript") or []
    if missing and not allow_missing_transcripts:
        raise ValueError(f"по {audit_name} эпизоды без транскрипта: {missing}. Перезапустите их тем же токеном и "
                         "повторите аудит; после трёх попыток добавьте --allow-missing-transcripts.")
    categories = audit_categories(report)
    units: dict[str, Unit] = {}
    for part in sorted({e["part"] for e in episodes}):
        units.update({u.unit_id: u for u in list_run_units(part, ctx)})
    cache: dict[str, tuple] = {}
    rows: list[dict] = []
    for ep in episodes:
        unit = units[ep["unit"]]
        if unit.unit_id not in cache:
            cache[unit.unit_id] = (unit.load(), unit.start())
        out = episode_outcome(read_journal(Path(ep["log"])), *cache[unit.unit_id])
        rows.append({
            "cluster": unit.cluster, "unit": unit.unit_id, "method": agent_label(ep["agent_model"]),
            "episode": ep["episode"], "agent_model": ep["agent_model"], "repeat": ep["repeat"], "k": ep["k"],
            "budget": ep["budget"], "unused_evaluations": ep["budget"] - out["evaluations_used"],
            # вызовы есть, а проверить их нельзя (нет транскрипта): как недействительный
            "valid": categories.get(ep["token"]) != "data_access" and not (ep["episode"] in missing and out["calls"]),
            "audit_category": categories.get(ep["token"], "unaudited"), **out, "hard": unit.hard,
            **{f"s_{k}": v for k, v in score(out["cost"], unit.optimum).items()},
        })
    target = dirs.data / "records.jsonl"
    with target.open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize_rows(rows)
    (dirs.data / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (dirs.data / "summary.md").write_text(render_summary(summary), encoding="utf-8")
    if is_test:
        for name in ("records.jsonl", "summary.json", "summary.md"):
            (dirs.data / name).chmod(0o600)
        info = {"run_id": run_id, "episodes": len(rows), "invalid": sum(not r["valid"] for r in rows),
                "form": sum(r["audit_category"] == "form" for r in rows), "submitted": sum(r["finished"] for r in rows),
                "no_call": sum(r["no_call"] for r in rows),
                "note": "записи, эталоны и сводка test лежат только в закрытой папке"}
        (dirs.public / "summary_test.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n",
                                                       encoding="utf-8")
    return summary


def summarize_rows(rows: list[dict]) -> dict:
    out = []
    for method in sorted({r["method"] for r in rows}):
        rs = [r for r in rows if r["method"] == method]
        valid = [r for r in rs if r["valid"]]

        def mean(key, items=valid):
            return fmean(r[key] for r in items) if items else None

        out.append({"method": method, "episodes": len(rs), "valid": len(valid),
                    "form": sum(r["audit_category"] == "form" for r in valid),
                    "no_call": sum(r["no_call"] for r in valid),
                    "start_fallback": sum(r["start_fallback"] for r in valid),
                    "used_start_share": mean("used_start"), "submitted_share": mean("finished"),
                    "mean_evaluations": mean("evaluations_used"), "mean_gap": mean("s_gap"),
                    "h1_share": mean("s_h1_success"), "score_mismatch_episodes": sum(bool(r["score_mismatch"]) for r in valid),
                    "rejected_submits": sum(r.get("rejected_submits", 0) for r in valid),
                    "batch_calls": sum(r.get("batch_calls", 0) for r in valid)})
    return {"rows": out, "episodes": len(rows), "invalid": sum(not r["valid"] for r in rows),
            "form": sum(r["valid"] and r["audit_category"] == "form" for r in rows)}


def render_summary(summary: dict) -> str:
    def f(v, pct=False):
        return "—" if v is None else (f"{100 * v:.1f}%" if pct else f"{v:.2f}")

    lines = [f"Эпизодов: {summary['episodes']}, недействительных по аудиту (доступ к данным): {summary['invalid']}, "
             f"с нарушением формы (действительны, считаются): {summary['form']}", "",
             "| метод | эпизодов | без вызовов | без сдачи и допустимых оценок | итог = старт | сдано | оценок | разрыв | разрыв <= 5% | расхождений | отклонено сдач | вызовов evaluate_batch |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary["rows"]:
        lines.append(f"| {r['method']} | {r['valid']}/{r['episodes']} | {r['no_call']} | {r['start_fallback']} | "
                     f"{f(r['used_start_share'], True)} | {f(r['submitted_share'], True)} | {f(r['mean_evaluations'])} | "
                     f"{f(r['mean_gap'], True)} | {f(r['h1_share'], True)} | {r['score_mismatch_episodes']} | {r['rejected_submits']} | "
                     f"{r['batch_calls']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, ctx: RunContext | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--audit", default="audit.json", help="файл отчёта аудита в каталоге прогона")
    ap.add_argument("--allow-missing-transcripts", action="store_true",
                    help="собрать, хотя по аудиту есть эпизоды без транскрипта (после трёх попыток запуска)")
    args = ap.parse_args(argv)
    ctx = ctx or RunContext.default()
    try:
        summary = collect(args.run_id, ctx=ctx, audit_name=args.audit,
                          allow_missing_transcripts=args.allow_missing_transcripts)
        head = json.loads((ctx.run_dir(args.run_id) / "episodes.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError) as exc:
        print(f"collect: {exc}", file=sys.stderr)
        return 1
    if head.get("test"):
        print(f"test: записано {summary['episodes']} эпизодов в закрытую папку (стоимости не печатаются).")
    else:
        print(render_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
