"""Подготовка прогона агентов C: демон эпизодов, регистрация эпизодов, манифест.

    .venv/bin/python -m dtllm.tasks.ihtc.runs.prepare experiments/ihtc/<план>.yaml --run-id ID [--socket PATH] [--lazy]
    .venv/bin/python -m dtllm.tasks.ihtc.runs.prepare experiments/ihtc/<план>.yaml --dry-run

`--dry-run` ничего не регистрирует и не создаёт: считает эпизоды по ячейкам сетки, проверяет наличие файлов и
печатает только числа. Эпизод на каждую комбинацию «единица × модель агента × повтор».
- tune/validation: `derived/experiments/ihtc/<run_id>/episodes.json` со всеми полями.
- test: в `derived/...` только токены, модели агентов, повторы, бюджет и непрозрачные id элементов; единица,
  канон и пути журналов только в `<closed C>/runs/<run_id>/episodes_private.json` (0600), там же журналы.
Каталог прогона создаётся заново: существующий не перезаписывается.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import secrets
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from dtllm.core.episodes.ctl import register
from dtllm.core.episodes.protocol import request
from dtllm.core.paths import REPO_ROOT
from dtllm.tasks.gsm.runs.prepare import ensure_daemon
from dtllm.tasks.ihtc.mcp_command import server_argv
from dtllm.tasks.ihtc.units import Unit

from . import VARIANT
from .plan import Plan, PlanError, PlanItem, RunDirs, check_run_id, load_plan
from .prompt import template_sha256
from .units import RunContext, list_run_units, split_hashes


@dataclass(frozen=True)
class Element:
    item: PlanItem
    unit: Unit


def expand_elements(plan: Plan, ctx: RunContext) -> list[Element]:
    """Элементы плана: единицы каждого пункта (для test читается закрытая папка)."""
    out: list[Element] = []
    for item in plan.items:
        units = list_run_units(item.part, ctx)
        if item.units != "all":
            wanted = set(item.units)
            unknown = wanted - {u.unit_id for u in units}
            if unknown:
                raise PlanError(f"{item.name}: единицы {sorted(unknown)} не входят в часть {item.part}.")
            units = [u for u in units if u.unit_id in wanted]
        if not units:
            raise PlanError(f"{item.name}: нет единиц.")
        out += [Element(item, u) for u in units]
    return out


def plan_grid(plan: Plan, ctx: RunContext | None = None) -> dict:
    """Сетка плана без регистрации. Только агрегаты: id, пути и значения эталонов не возвращаются."""
    ctx = (ctx or RunContext.default()).for_wave(plan.wave)
    elements = expand_elements(plan, ctx)
    hashes = split_hashes(ctx, plan.is_test)
    cells: dict[tuple, dict] = {}
    for el in elements:
        for model in el.item.agent_models:
            c = cells.setdefault((el.item.name, model), {
                "item": el.item.name, "part": el.item.part, "agent_model": model, "units": 0,
                "repeats": el.item.repeats, "k": el.item.budget_k, "episodes": 0})
            c["units"] += 1
            c["episodes"] += el.item.repeats
    return {
        "plan_sha256": plan.sha256, **hashes, "test": plan.is_test, "template": plan.template,
        "audit_rule": plan.audit_rule, "wave": plan.wave, "cells": list(cells.values()),
        "harness": [(i.name, i.min_evaluations, i.batch) for i in plan.items if i.min_evaluations or i.batch],
        "episodes_total": sum(c["episodes"] for c in cells.values()),
        "units_total": len({(e.item.name, e.unit.unit_id) for e in elements}),
        "hard_units": sum(e.unit.hard for e in elements),
        "baseline_runs": sum(len(e.item.baseline_methods) * len(e.item.baseline_seeds) for e in elements),
        "missing_canon_files": sum(not e.unit.canon_path.exists() for e in elements),
        "test_canons_outside_closed": sum(e.item.part == "test" and ctx.layout.closed not in e.unit.canon_path.parents
                                          for e in elements),
    }


def render_grid(grid: dict) -> str:
    lines = [f"план sha256 {grid['plan_sha256'][:12]}…, разбиение {grid['split_sha256'][:12]}…, test: {grid['test']}, "
             f"единиц в пунктах: {grid['units_total']} (трудных: {grid['hard_units']}), эпизодов агентов: "
             f"{grid['episodes_total']}, запусков простых методов: {grid['baseline_runs']}, шаблон {grid['template']}, "
             f"аудит {grid['audit_rule']}" + (f", волна {grid['wave']}" if grid["wave"] != "v1" else ""),
             f"нет файла канона: {grid['missing_canon_files']}, каноны test вне закрытой папки: "
             f"{grid['test_canons_outside_closed']}", "",
             "| пункт | агент | единиц | повторов | K | эпизодов |", "|---|---|---|---|---|---|"]
    lines += [f"| {c['item']} | {c['agent_model']} | {c['units']} | {c['repeats']} | {c['k']} | {c['episodes']} |"
              for c in grid["cells"]]
    lines += [f"harness {name}: min_evaluations {m}, batch {str(b).lower()}" for name, m, b in grid["harness"]]
    return "\n".join(lines)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def prepare(plan: Plan, run_id: str, *, ctx: RunContext | None = None, socket: str | None = None,
            lazy: bool = False) -> dict:
    """Зарегистрировать эпизоды плана; вернуть открытый манифест (приватный записан в закрытую папку)."""
    ctx = (ctx or RunContext.default()).for_wave(plan.wave)
    check_run_id(run_id)
    is_test = plan.is_test
    dirs = RunDirs.of(ctx, run_id, is_test)
    elements = expand_elements(plan, ctx)
    hashes = split_hashes(ctx, is_test)
    if not any(i.agent_models for i in plan.items):
        raise PlanError("в плане нет agent_models: нечего регистрировать.")
    dirs.create()
    (dirs.public / "plan.yaml").write_text(plan.text, encoding="utf-8")
    path = ensure_daemon(socket, dirs.public / "daemon.log")
    salt = secrets.token_hex(8)
    entries: list[dict] = []
    try:
        for el in elements:
            item, unit = el.item, el.unit
            opaque = ("it-" + hashlib.sha256((salt + unit.unit_id).encode()).hexdigest()[:8]) if is_test else unit.unit_id
            for model in item.agent_models:
                for repeat in range(item.repeats):
                    ep = f"ep{len(entries) + 1:04d}"
                    log = dirs.data / "logs" / f"{ep}.jsonl"
                    argv = server_argv(unit.canon_path, budget=item.budget_k, log=log,
                                       min_evaluations=item.min_evaluations, batch=item.batch)
                    token = register(path, argv, log.with_suffix(".driver.jsonl"), lazy=lazy)
                    entries.append({
                        "episode": ep, "token": token, "item": opaque, "variant": VARIANT, "agent_model": model,
                        "repeat": repeat, "k": item.budget_k, "budget": item.budget_k, "attempt": 1,
                        "min_evaluations": item.min_evaluations, "batch": item.batch,
                        "plan_item": item.name, "unit": unit.unit_id, "part": item.part,
                        "canon": str(unit.canon_path), "log": str(log),
                        "driver_log": str(log.with_suffix(".driver.jsonl")),
                    })
    except Exception:
        for e in entries:
            try:
                request(path, {"op": "close", "token": e["token"]}, timeout=30)
            except OSError:
                pass
        raise
    head = {
        "run_id": run_id, "version": 1, "family": "C",
        "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "plan_sha256": plan.sha256, "prompt_template": plan.template, "prompt_sha256": template_sha256(plan.template),
        **hashes, "audit_rule": plan.audit_rule, "socket": path, "git_commit": _git_commit(), "test": is_test,
        "episodes_total": len(entries),
    }
    if plan.wave != "v1":
        head["wave"] = plan.wave      # по нему следующие шаги находят закрытую папку волны
    public = {**head, "episodes": entries}
    if is_test:
        private = dirs.private / "episodes_private.json"
        private.write_text(json.dumps(public, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        private.chmod(0o600)
        keys = ("episode", "token", "item", "variant", "agent_model", "repeat", "k", "budget", "attempt",
                "min_evaluations", "batch")
        public = {**head, "episodes": [{k: e[k] for k in keys} for e in entries]}
    (dirs.public / "episodes.json").write_text(json.dumps(public, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return public


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--run-id")
    ap.add_argument("--socket", default=None)
    ap.add_argument("--dry-run", action="store_true", help="только посчитать эпизоды и проверить файлы")
    ap.add_argument("--lazy", action="store_true",
                    help="серверы эпизодов стартуют при первом обращении агента (для больших прогонов)")
    args = ap.parse_args(argv)
    if not args.dry_run and not args.run_id:
        ap.error("нужен --run-id (или --dry-run)")
    try:
        if args.dry_run:
            print(render_grid(plan_grid(load_plan(args.plan))))
            return 0
        manifest = prepare(load_plan(args.plan), args.run_id, socket=args.socket, lazy=args.lazy)
    except (PlanError, OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"prepare: {exc}", file=sys.stderr)
        return 1
    print(f"прогон {manifest['run_id']}: эпизодов {manifest['episodes_total']}, сокет {manifest['socket']}, "
          f"промпт {manifest['prompt_template']} {manifest['prompt_sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
