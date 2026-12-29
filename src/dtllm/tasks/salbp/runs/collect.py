"""Сбор результатов прогона агентов B: журналы сервера -> записи.

    .venv/bin/python -m dtllm.tasks.salbp.runs.collect --run-id ID [--audit audit.json]

Для каждого эпизода читает журнал сервера. Решение эпизода: сданное (`episode_end.submitted`), иначе лучшее
по нашему оценщику среди допустимых оценённых (правило предрегистрации); `finished` = было ли `submit`. Число
станций пересчитывается нашим оценщиком (`model.evaluate`), значение сервера (`internal_cost`) служит проверкой
(`score_mismatch`). Эталон единицы (доказанный оптимум `m*`) берётся из `runs.units` (для test только из закрытой
папки, и только этим модулем).

Запись (`records.jsonl`, строка на эпизод): `cluster` (исходный граф), `unit`, `method` (`agent_<вариант>_<модель>`),
`repeat`, `cost` (число станций лучшего допустимого решения или None), `finished`, `parse_errors`, `valid`,
`audit_category`, `ref` (= m*), `gap` = `cost − m*` (станции), `h1_success` = 1, если `cost == m*`, `hard`,
`filter_passed`, `kind`, `solution` (назначение) и служебные поля. Успех H1 B: число станций равно доказанному
оптимуму (меньше быть не может: оптимум доказан).

Аудит (`audit.json`, правило v3) даёт `audit_category`: `data_access` (недействителен, `valid = False`, исключается из
анализа; после трёх неудачных попыток засчитывается неуспехом), `form` (действителен, считается), `ok`,
`unaudited` (аудита нет, эпизод действителен). У test записи и сводка лежат в закрытой папке B, в `derived/...`
пишется только `summary_test.json` с числом эпизодов.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean

from dtllm.tasks.gsm.runs.collect import audit_categories
from dtllm.tasks.salbp.model.evaluate import evaluate

from .plan import RunDirs
from .units import RunContext, RunUnit, list_run_units

BUDGET_ERROR = "бюджет исчерпан"


def read_journal(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def agent_label(variant: str, agent_model: str) -> str:
    return f"agent_{variant}_{agent_model}"


def to_assignment(solution: dict) -> dict[int, int]:
    return {int(k): v for k, v in solution.items()}


def episode_outcome(records: list[dict], inst) -> dict:
    """Итог эпизода по журналу сервера: сданное или лучшее допустимое решение, пересчитанное нашим оценщиком."""
    calls = [r for r in records if r.get("event") == "call"]
    end = next((r for r in reversed(records) if r.get("event") == "episode_end"), None)
    solutions = {r["solution_id"]: r["solution"] for r in calls if r.get("solution_id") and r.get("solution")}
    rescored: dict[str, int | None] = {}
    mismatches = 0
    for r in calls:
        sid = r.get("solution_id")
        if not sid or sid in rescored:
            continue
        res = evaluate(inst, to_assignment(solutions[sid]))
        rescored[sid] = res.n_stations if res.feasible else None
        if r.get("internal_cost") != rescored[sid]:
            mismatches += 1
    submitted = end.get("submitted") if end else None
    finished = bool(submitted)
    if finished:
        chosen, cost = submitted, rescored.get(submitted)
    else:
        feasible = {sid: c for sid, c in rescored.items() if c is not None}
        chosen = min(feasible, key=lambda s: (feasible[s], s)) if feasible else None
        cost = feasible[chosen] if chosen else None
    parse_errors = sum(1 for r in calls if r.get("is_error") and (r.get("result") or {}).get("error") != BUDGET_ERROR)
    infeasible = [r for r in calls if r.get("charged") and r.get("solution_id") and rescored.get(r["solution_id"]) is None]
    kinds: dict[str, int] = {}
    for r in infeasible:   # типы нарушений видны только при включённой обратной связи
        for v in (r.get("result") or {}).get("violations") or []:
            kinds[v["kind"]] = kinds.get(v["kind"], 0) + 1
    return {"cost": cost, "chosen": chosen, "solution": solutions.get(chosen) if chosen else None,
            "finished": finished, "parse_errors": parse_errors,
            "evaluations_used": sum(1 for r in calls if r.get("charged")),
            "reason": end.get("reason") if end else "no_episode_end", "has_end": end is not None,
            "calls": len(calls), "score_mismatch": mismatches, "infeasible_evaluations": len(infeasible),
            "violation_kinds": kinds}


def score(cost: int | None, m_star: int) -> dict:
    """Оценка результата по эталону: разрыв в станциях и успех H1 (cost == m*; меньше m* быть не может)."""
    return {"ref": m_star, "feasible": cost is not None, "gap": None if cost is None else cost - m_star,
            "h1_success": int(cost is not None and cost <= m_star)}


def load_audit(dirs: RunDirs, name: str = "audit.json") -> dict:
    path = dirs.public / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def read_manifest(ctx: RunContext, run_id: str) -> tuple[dict, RunDirs, list[dict]]:
    head = json.loads((ctx.derived / "experiments" / "salbp" / run_id / "episodes.json").read_text(encoding="utf-8"))
    dirs = RunDirs.of(ctx, run_id, bool(head.get("test")))
    episodes = (json.loads((dirs.private / "episodes_private.json").read_text(encoding="utf-8"))["episodes"]
                if head.get("test") else head["episodes"])
    return head, dirs, episodes


def collect(run_id: str, *, ctx: RunContext | None = None, audit_name: str = "audit.json") -> dict:
    ctx = ctx or RunContext.default()
    head, dirs, episodes = read_manifest(ctx, run_id)
    is_test = bool(head.get("test"))
    categories = audit_categories(load_audit(dirs, audit_name))
    units: dict[str, RunUnit] = {}
    for part in sorted({e["part"] for e in episodes}):
        units.update({u.unit_id: u for u in list_run_units(part, ctx)})
    insts: dict[str, object] = {}
    rows: list[dict] = []
    for ep in episodes:
        unit = units[ep["unit"]]
        inst = insts.setdefault(unit.unit_id, unit.load())
        out = episode_outcome(read_journal(Path(ep["log"])), inst)
        category = categories.get(ep["token"], "unaudited")
        rows.append({
            "cluster": unit.cluster, "unit": unit.unit_id, "method": agent_label(ep["variant"], ep["agent_model"]),
            "repeat": ep["repeat"], "cost": out["cost"], "finished": out["finished"], "parse_errors": out["parse_errors"],
            "episode": ep["episode"], "variant": ep["variant"], "agent_model": ep["agent_model"], "k": ep["k"],
            "budget": ep["budget"], "valid": category != "data_access", "audit_category": category,
            "evaluations_used": out["evaluations_used"], "reason": out["reason"], "has_end": out["has_end"],
            "calls": out["calls"], "score_mismatch": out["score_mismatch"], "chosen": out["chosen"],
            "infeasible_evaluations": out["infeasible_evaluations"], "violation_kinds": out["violation_kinds"],
            "solution": out["solution"], "kind": unit.kind, "hard": unit.hard, "filter_passed": unit.filter_passed,
            **{f"s_{k}": v for k, v in score(out["cost"], unit.m_star).items()},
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
                "note": "записи, эталоны и сводка test лежат только в закрытой папке"}
        (dirs.public / "summary_test.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n",
                                                       encoding="utf-8")
    return summary


def load_records(run_data_dir: Path, name: str = "records.jsonl") -> list[dict]:
    return [json.loads(line) for line in (Path(run_data_dir) / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_rows(rows: list[dict]) -> dict:
    out = []
    for method in sorted({r["method"] for r in rows}):
        rs = [r for r in rows if r["method"] == method]
        valid = [r for r in rs if r["valid"]]
        gaps = [r["s_gap"] for r in valid if r.get("s_gap") is not None]
        out.append({
            "method": method, "episodes": len(rs), "valid": len(valid),
            "form": sum(r.get("audit_category") == "form" for r in valid),
            "no_feasible": sum(r["cost"] is None for r in valid),
            "submitted_share": fmean(r["finished"] for r in valid) if valid else None,
            "parse_error_share": fmean(r["parse_errors"] > 0 for r in valid) if valid else None,
            "mean_evaluations": fmean(r["evaluations_used"] for r in valid) if valid else None,
            "mean_gap": fmean(gaps) if gaps else None,
            "h1_share": fmean(r["s_h1_success"] for r in valid) if valid else None,
            "score_mismatch_episodes": sum(1 for r in valid if r["score_mismatch"]),
        })
    return {"rows": out, "episodes": len(rows), "invalid": sum(not r["valid"] for r in rows),
            "form": sum(1 for r in rows if r["valid"] and r.get("audit_category") == "form")}


def render_summary(summary: dict) -> str:
    def f(v, pct=False):
        return "—" if v is None else (f"{100 * v:.1f}%" if pct else f"{v:.3f}")

    lines = [f"Эпизодов: {summary['episodes']}, недействительных по аудиту (доступ к данным): {summary['invalid']}, "
             f"с нарушением формы (действительны, считаются): {summary.get('form', 0)}", "",
             "| метод | эпизодов | форма | без решения | сдано | ошибки разбора | оценок | разрыв, станций | доля m = m* |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in summary["rows"]:
        lines.append(f"| {r['method']} | {r['valid']}/{r['episodes']} | {r.get('form', 0)} | {r['no_feasible']} | "
                     f"{f(r['submitted_share'], True)} | {f(r['parse_error_share'], True)} | {f(r['mean_evaluations'])} | "
                     f"{f(r['mean_gap'])} | {f(r['h1_share'], True)} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--audit", default="audit.json", help="файл отчёта аудита в каталоге прогона")
    args = ap.parse_args(argv)
    ctx = RunContext.default()
    try:
        summary = collect(args.run_id, ctx=ctx, audit_name=args.audit)
        head = json.loads((ctx.derived / "experiments" / "salbp" / args.run_id / "episodes.json").read_text(encoding="utf-8"))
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
