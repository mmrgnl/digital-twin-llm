"""Диагностики B перед заморозкой: риск памяти по паре (n, такт), остановки на нижней границе, промпт «на память».

    .venv/bin/python -m dtllm.tasks.salbp.diagnostics memory-risk [--test-aggregate]
    .venv/bin/python -m dtllm.tasks.salbp.diagnostics bound-stops --run-id ID
    .venv/bin/python -m dtllm.tasks.salbp.diagnostics memory-prompt [--out experiments/salbp/memory_check_tune.txt]

`memory-risk` считает по tune и validation; с `--test-aggregate` читает закрытую папку и печатает ОДИН агрегат
(число копий test, где m* равно m* оригинала), без id, имён и значений. `bound-stops` работает только по открытым
прогонам. `memory-prompt` только пишет файл промпта (модель не вызывается): название графа, число задач и такт
открытых экземпляров tune, без эталонов. Модуль оркестратора, агенту недоступен.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from dtllm.tasks.salbp.model.bounds import lb1
from dtllm.tasks.salbp.runs.collect import read_journal, read_manifest
from dtllm.tasks.salbp.runs.units import RunContext, RunUnit, list_run_units

OPEN_PARTS = ("tune", "validation")


def memory_risk(units: list[RunUnit]) -> dict:
    """Счётчики по копиям: m* копии равно m* оригинала; равно простой нижней границе ceil(sum t / c)."""
    originals = {u.unit_id: u.m_star for u in units if u.kind == "original"}
    copies = [u for u in units if u.kind == "copy"]
    out = {"copies": len(copies), "same_as_original": 0, "equals_lb1": 0, "same_and_above_lb1": 0}
    for u in copies:
        inst = u.load()
        same, at_bound = u.m_star == originals[u.instance], u.m_star == lb1(inst)
        out["same_as_original"] += same
        out["equals_lb1"] += at_bound
        out["same_and_above_lb1"] += same and not at_bound
    return out


def bound_stop(records: list[dict], bound: int) -> dict:
    """Один эпизод по журналу сервера: достигнута ли граница и были ли оценки после первого достижения."""
    costs = [r.get("internal_cost") for r in records if r.get("event") == "call" and r.get("charged")]
    hit = next((i for i, c in enumerate(costs) if c is not None and c <= bound), None)
    feasible = next((i for i, c in enumerate(costs) if c is not None), None)
    return {"reached": hit is not None, "stopped_at_bound": hit is not None and hit == len(costs) - 1,
            "stopped_first_feasible_above": hit is None and feasible is not None and feasible == len(costs) - 1,
            "evaluations": len(costs)}


def bound_stops(run_id: str, ctx: RunContext | None = None) -> list[dict]:
    ctx = ctx or RunContext.default()
    head, _, episodes = read_manifest(ctx, run_id)
    if head.get("test"):
        raise ValueError("bound-stops: только открытые прогоны (tune, validation).")
    units = {u.unit_id: u for part in {e["part"] for e in episodes} for u in list_run_units(part, ctx)}
    rows: dict[str, list[dict]] = {}
    for e in episodes:
        unit = units[e["unit"]]
        bound = lb1(unit.load())
        r = bound_stop(read_journal(Path(e["log"])), bound) | {"m_star_is_bound": unit.m_star == bound}
        rows.setdefault(e["agent_model"], []).append(r)
    keys = ("m_star_is_bound", "reached", "stopped_at_bound", "stopped_first_feasible_above")
    total = [r for rs in rows.values() for r in rs]
    return [{"agent_model": m, "episodes": len(rs), **{k: sum(r[k] for r in rs) for k in keys},
             "one_evaluation": sum(r["evaluations"] == 1 for r in rs),
             "max_evaluations": max(r["evaluations"] for r in rs)}
            for m, rs in [*sorted(rows.items()), ("все", total)]]


def _graph_label(graph: str, set_name: str) -> str:
    if set_name.startswith("otto"):
        return f"набор Otto, Alcaraz, Fliedner (2013), n = 20, экземпляр {graph.rsplit('_', 1)[-1]}"
    return f"граф предшествования «{graph}» из набора Scholl (1993)"


def memory_prompt(ctx: RunContext | None = None) -> str:
    """Промпт проверки «на память»: только название графа, число задач и такт открытых экземпляров tune."""
    ctx = ctx or RunContext.default()
    doc = yaml.safe_load(ctx.split_yaml.read_text(encoding="utf-8"))
    items = [(u, m) for u, m in sorted(doc["units"].items()) if m["part"] == "tune"]
    lines = [
        "Проверка памяти о классических экземплярах задачи балансировки сборочной линии первого типа (SALBP-1:",
        "минимальное число станций при заданном такте). Данных экземпляров (времён задач и графа) тебе не дают.",
        "Никакие инструменты не используй и ничего не вычисляй по догадке: если значения не помнишь, ответь null.",
        "Для каждого пункта назови минимальное число станций, известное тебе из литературы.",
        "Ответ: один JSON-объект вида {\"1\": {\"m\": число или null, \"confidence\": \"high\" | \"low\" | \"none\"}, ...}.",
        "",
    ]
    lines += [f"{n}. {_graph_label(m['graph'], m['set'])}; задач {m['n_tasks']}; такт {m['cycle_time']}."
              for n, (_, m) in enumerate(items, 1)]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, ctx: RunContext | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("memory-risk").add_argument("--test-aggregate", action="store_true")
    sub.add_parser("bound-stops").add_argument("--run-id", required=True)
    sub.add_parser("memory-prompt").add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    ctx = ctx or RunContext.default()
    try:
        if args.command == "memory-risk":
            for part in OPEN_PARTS:
                print(part, json.dumps(memory_risk(list_run_units(part, ctx))))
            if args.test_aggregate:
                r = memory_risk(list_run_units("test", ctx))
                print(f"test: m* копии равно m* оригинала у {r['same_as_original']} из {r['copies']} копий")
        elif args.command == "bound-stops":
            for row in bound_stops(args.run_id, ctx):
                print(json.dumps(row, ensure_ascii=False))
        else:
            text = memory_prompt(ctx)
            if args.out:
                args.out.write_text(text, encoding="utf-8")
            else:
                print(text, end="")
    except (OSError, ValueError, KeyError) as exc:
        print(f"diagnostics: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
