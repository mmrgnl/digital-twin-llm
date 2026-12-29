"""Сбор результатов прогона агентов: журналы сервера -> RunRecord.

    .venv/bin/python -m dtllm.tasks.gsm.runs.collect --run-id ID

Для каждого эпизода читает журнал сервера. Решение эпизода: сданное (`episode_end.submitted`), иначе
лучшее по нашему оценщику среди допустимых оценённых (`best_so_far`, правило предрегистрации,
раздел 3); `finished` = было ли `submit`. Стоимость пересчитывается нашим оценщиком в модели
оценки эпизода (значение сервера служит только проверкой). Эталон единицы берётся из `units`
(для test только из закрытой папки, и только этим модулем).

Результаты: `records.jsonl` (строка = RunRecord + служебные поля) и `summary.json`/`summary.md`.
У test записи и сводка лежат в `<closed>/runs/<run_id>/`, а в `derived/...` пишется только
`summary_test.json` с числом эпизодов (без стоимостей и эталонов).
Аудит (`audit.json`, правило v2) даёт эпизоду `audit_category`: `data_access` (доступ к данным: эпизод
недействителен, `valid = False`, в основную сводку и записи для анализа не попадает, его нужно перезапустить;
после трёх неудачных попыток эпизод засчитывается неуспехом, cost = None), `form` (нарушение формы команды:
эпизод действителен, число таких эпизодов считается и выводится в сводке), `ok` (нарушений нет),
`unaudited` (аудита или транскрипта нет; эпизод считается действительным).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean

from dtllm.tasks.gsm.analysis import RunRecord, cluster_scores
from dtllm.tasks.gsm.model.evaluate import evaluate
from dtllm.tasks.gsm.split.layout import Layout

from .plan import RunDirs
from .scoring import score
from .units import Unit, UnitRef, unit_reference

BUDGET_ERROR = "бюджет исчерпан"


def read_journal(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def agent_label(variant: str, agent_model: str, cost_info: str = "full") -> str:
    """Метка метода; при скрытой стоимости (A-v2) режим добавляется суффиксом, чтобы form и hidden не слились."""
    base = f"agent_{variant}_{agent_model}"
    return base if cost_info == "full" else f"{base}_{cost_info}"


def episode_outcome(records: list[dict], chain, eval_model: str) -> dict:
    """Итог эпизода по журналу сервера: сданное или лучшее допустимое решение, пересчитанное нашим оценщиком."""
    calls = [r for r in records if r.get("event") == "call"]
    end = next((r for r in reversed(records) if r.get("event") == "episode_end"), None)
    solutions: dict[str, dict] = {r["solution_id"]: r["solution"] for r in calls if r.get("solution_id") and r.get("solution")}
    rescored: dict[str, float | None] = {}
    mismatches = 0
    for r in calls:
        sid = r.get("solution_id")
        if not sid or sid in rescored:
            continue
        res = evaluate(chain, solutions[sid], eval_model)
        rescored[sid] = res.cost if res.feasible else None
        internal = r.get("internal_cost")
        if (internal is None) != (rescored[sid] is None) or (
                internal is not None and abs(internal - rescored[sid]) > 1e-6 * max(1.0, abs(internal))):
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
    return {"cost": cost, "chosen": chosen, "solution": solutions.get(chosen) if chosen else None, "finished": finished, "parse_errors": parse_errors,
            "evaluations_used": sum(1 for r in calls if r.get("charged")),
            "reason": end.get("reason") if end else "no_episode_end", "has_end": end is not None,
            "calls": len(calls), "score_mismatch": mismatches}


def load_audit(dirs: RunDirs, name: str = "audit.json") -> dict:
    path = dirs.public / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def audit_categories(audit: dict) -> dict[str, str]:
    """Токен -> `data_access` | `form` | `ok` по отчёту аудита (токенов без транскрипта в словаре нет)."""
    out = {t["own_token"]: "ok" for t in audit.get("transcripts", []) if t.get("own_token")}
    out.update({t: "form" for t in (audit.get("form_tokens") or {})})
    out.update({t: "data_access" for t in (audit.get("invalid_tokens") or {})})
    return out


def collect(run_id: str, *, layout: Layout | None = None, audit_name: str = "audit.json") -> dict:
    layout = layout or Layout.default()
    public_manifest = layout.derived / "experiments" / "gsm" / run_id / "episodes.json"
    head = json.loads(public_manifest.read_text(encoding="utf-8"))
    is_test = bool(head.get("test"))
    dirs = RunDirs.of(layout, run_id, is_test)
    episodes = json.loads((dirs.private / "episodes_private.json").read_text(encoding="utf-8"))["episodes"] if is_test \
        else head["episodes"]
    categories = audit_categories(load_audit(dirs, audit_name))
    refs: dict[str, UnitRef] = {}
    rows: list[dict] = []
    for ep in episodes:
        unit_id = ep["unit"]
        if unit_id not in refs:
            unit = Unit(unit_id, ep["cluster"], ep["part"], ep["kind"], Path(ep["canon"]))
            refs[unit_id] = unit_reference(unit, layout)
        ref = refs[unit_id]
        chain = ref.unit.load_chain()
        out = episode_outcome(read_journal(Path(ep["log"])), chain, ep["eval_model"])
        audit_category = categories.get(ep["token"], "unaudited")
        valid = audit_category != "data_access"
        rows.append({
            "cluster": ref.unit.cluster, "unit": unit_id, "method": agent_label(ep["variant"], ep["agent_model"], ep.get("cost_info", "full")),
            "cost_info": ep.get("cost_info", "full"),
            "repeat": ep["repeat"], "eval_model": ep["eval_model"], "cost": out["cost"], "finished": out["finished"],
            "parse_errors": out["parse_errors"], "episode": ep["episode"], "variant": ep["variant"],
            "agent_model": ep["agent_model"], "k": ep["k"], "budget": ep["budget"], "valid": valid,
            "audit_category": audit_category,
            "evaluations_used": out["evaluations_used"], "reason": out["reason"], "has_end": out["has_end"],
            "calls": out["calls"], "score_mismatch": out["score_mismatch"], "chosen": out["chosen"],
            "solution": out["solution"],
            **{f"s_{k}": v for k, v in score(out["cost"], ref, ep["eval_model"]).items() if k != "cost"},
        })
    target = dirs.data / "records.jsonl"
    with target.open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize_rows(rows, refs)
    (dirs.data / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (dirs.data / "summary.md").write_text(render_summary(summary), encoding="utf-8")
    if is_test:
        info = {"run_id": run_id, "episodes": len(rows), "invalid": sum(not r["valid"] for r in rows),
                "form": sum(r["audit_category"] == "form" for r in rows), "submitted": sum(r["finished"] for r in rows),
                "note": "записи, эталоны и сводка test лежат только в закрытой папке"}
        (dirs.public / "summary_test.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return summary


def run_records(rows: list[dict]) -> list[RunRecord]:
    """Записи для analysis.py: только действительные эпизоды."""
    return [RunRecord(r["cluster"], r["unit"], r["method"], r["repeat"], r["eval_model"], r["cost"],
                      r["finished"], r["parse_errors"]) for r in rows if r.get("valid", True)]


def load_records(run_data_dir: Path, name: str = "records.jsonl") -> list[dict]:
    return [json.loads(line) for line in (run_data_dir / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_rows(rows: list[dict], refs: dict[str, UnitRef]) -> dict:
    analysis_refs = {u: r.to_analysis() for u, r in refs.items()}
    records = run_records(rows)
    groups = sorted({(r["method"], r["eval_model"]) for r in rows})
    out = []
    for method, model in groups:
        rs = [r for r in rows if r["method"] == method and r["eval_model"] == model]
        valid = [r for r in rs if r["valid"]]
        h1 = cluster_scores(records, analysis_refs, hypothesis="H1", method=method) if model == "moncayo" else {}
        h2 = cluster_scores(records, analysis_refs, hypothesis="H2", method=method) if model == "corrected" else {}
        gaps = [r["s_gap"] for r in valid if r.get("s_gap") is not None]
        out.append({
            "method": method, "eval_model": model, "episodes": len(rs), "valid": len(valid),
            "form": sum(r.get("audit_category") == "form" for r in valid),
            "no_feasible": sum(r["cost"] is None for r in valid),
            "submitted_share": fmean(r["finished"] for r in valid) if valid else None,
            "parse_error_share": fmean(r["parse_errors"] > 0 for r in valid) if valid else None,
            "mean_evaluations": fmean(r["evaluations_used"] for r in valid) if valid else None,
            "mean_gap": fmean(gaps) if gaps else None,
            "A1_h1_share": fmean(h1.values()) if h1 else None, "A2_h2_share": fmean(h2.values()) if h2 else None,
            "score_mismatch_episodes": sum(1 for r in valid if r["score_mismatch"]),
        })
    return {"rows": out, "episodes": len(rows), "invalid": sum(not r["valid"] for r in rows),
            "form": sum(1 for r in rows if r["valid"] and r.get("audit_category") == "form")}


def render_summary(summary: dict) -> str:
    def f(v, pct=False):
        return "—" if v is None else (f"{100 * v:.1f}%" if pct else f"{v:.3f}")

    lines = [f"Эпизодов: {summary['episodes']}, недействительных по аудиту (доступ к данным): {summary['invalid']}, "
             f"с нарушением формы (действительны, считаются): {summary.get('form', 0)}", "",
             "| метод | модель | эпизодов | форма | без решения | сдано | ошибки разбора | оценок | разрыв | A1 | A2 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary["rows"]:
        lines.append(f"| {r['method']} | {r['eval_model']} | {r['valid']}/{r['episodes']} | {r.get('form', 0)} | {r['no_feasible']} | "
                     f"{f(r['submitted_share'], True)} | {f(r['parse_error_share'], True)} | {f(r['mean_evaluations'])} | "
                     f"{f(r['mean_gap'], True)} | {f(r['A1_h1_share'], True)} | {f(r['A2_h2_share'], True)} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--audit", default="audit.json", help="файл отчёта аудита в каталоге прогона (audit_v3.json и т. п.)")
    args = ap.parse_args(argv)
    layout = Layout.default()
    try:
        summary = collect(args.run_id, layout=layout, audit_name=args.audit)
        manifest = json.loads((layout.derived / "experiments" / "gsm" / args.run_id / "episodes.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError) as exc:
        print(f"collect: {exc}", file=sys.stderr)
        return 1
    if manifest.get("test"):
        print(f"test: записано {summary['episodes']} эпизодов в закрытую папку (стоимости не печатаются).")
    else:
        print(render_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
