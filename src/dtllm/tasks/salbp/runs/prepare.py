"""Подготовка прогона агентов B: демон эпизодов, регистрация эпизодов, манифест.

    .venv/bin/python -m dtllm.tasks.salbp.runs.prepare experiments/salbp/<план>.yaml --run-id ID [--socket PATH] [--lazy]
    .venv/bin/python -m dtllm.tasks.salbp.runs.prepare experiments/salbp/<план>.yaml --dry-run

`--dry-run` ничего не регистрирует и не создаёт (ни демона, ни каталогов): считает эпизоды по ячейкам сетки,
проверяет, что файлы канонов и эталонов единиц на месте, и печатает только числа (для test без id копий,
путей и значений эталонов).

Регистрирует по эпизоду на каждую комбинацию «единица × вариант × модель агента × повтор» (`episode_register`
через общий драйвер `dtllm.core.episodes`) и пишет манифест; формат как у A (`docs/architecture.md`).
- tune/validation: `derived/experiments/salbp/<run_id>/episodes.json` со всеми полями (токен, единица, кластер,
  вариант, модель агента, повтор, бюджет, пути канона и журналов).
- test: в `derived/...` только токены, варианты, модели агентов, повторы, бюджет и непрозрачные id элементов
  (`it-` + хэш с солью прогона); единица, кластер, канон и пути журналов только в
  `<closed B>/runs/<run_id>/episodes_private.json` (права 0600). Журналы и записи test тоже в закрытой папке.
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
from dtllm.core.episodes.protocol import DEFAULT_SOCKET, request
from dtllm.tasks.gsm.runs.prepare import ensure_daemon
from dtllm.tasks.gsm.runs.variants import VARIANTS
from dtllm.tasks.salbp.mcp_command import server_argv
from dtllm.tasks.salbp.paths import REPO_ROOT
from dtllm.tasks.salbp.search import STOCHASTIC

from .plan import Plan, PlanError, PlanItem, RunDirs, check_run_id, load_plan
from .prompt import template_sha256
from .units import RunContext, RunUnit, list_run_units


@dataclass(frozen=True)
class Element:
    item: PlanItem
    unit: RunUnit


def expand_elements(plan: Plan, ctx: RunContext) -> list[Element]:
    """Элементы плана: единицы каждого пункта (для test читается закрытая папка)."""
    out: list[Element] = []
    for item in plan.items:
        kind = item.units if isinstance(item.units, str) else "all"
        units = list_run_units(item.part, ctx, kind=kind, clusters=item.clusters)
        if not isinstance(item.units, str):
            wanted = set(item.units)
            known = {u.unit_id for u in units}
            if wanted - known:
                raise PlanError(f"{item.name}: единицы {sorted(wanted - known)} не входят в часть {item.part}.")
            units = [u for u in units if u.unit_id in wanted]
        if not units:
            raise PlanError(f"{item.name}: нет единиц.")
        out += [Element(item, u) for u in units]
    return out


def plan_grid(plan: Plan, ctx: RunContext | None = None) -> dict:
    """Сетка плана без регистрации: число эпизодов по ячейкам (пункт × вариант × модель агента), число единиц,
    проверка файлов. Только агрегаты: id копий, пути и значения эталонов не возвращаются.

    Для test проверяется ещё, что каноны и эталоны копий лежат в закрытой папке, а не в derived/.
    """
    ctx = ctx or RunContext.default()
    elements = expand_elements(plan, ctx)
    cells: dict[tuple, dict] = {}
    missing = missing_ref = outside_closed = 0
    for el in elements:
        item, unit = el.item, el.unit
        missing += not unit.canon_path.exists()
        missing_ref += not unit.ref_path.exists()
        if item.part == "test" and unit.kind == "copy" and ctx.layout.closed not in unit.canon_path.parents:
            outside_closed += 1
        for variant in item.variants:
            for agent_model in item.agent_models:
                c = cells.setdefault((item.name, variant, agent_model), {
                    "item": item.name, "part": item.part, "variant": variant, "agent_model": agent_model,
                    "units": 0, "repeats": item.repeats, "k": item.budget_k, "episodes": 0})
                c["units"] += 1
                c["episodes"] += item.repeats
    baseline_runs = 0
    for el in elements:
        for m in el.item.baseline_methods:
            baseline_runs += len(el.item.baseline_seeds) if m in STOCHASTIC else 1
    clusters = {(e.item.name, e.unit.cluster) for e in elements}
    return {
        "plan_sha256": plan.sha256, "test": plan.is_test, "template": plan.template, "audit_rule": plan.audit_rule,
        "cells": list(cells.values()), "episodes_total": sum(c["episodes"] for c in cells.values()),
        "units_total": len({(e.item.name, e.unit.unit_id) for e in elements}), "clusters_total": len(clusters),
        "hard_units": sum(e.unit.hard for e in elements), "baseline_runs": baseline_runs,
        "missing_canon_files": missing, "missing_reference_files": missing_ref,
        "test_canons_outside_closed": outside_closed,
    }


def render_grid(grid: dict) -> str:
    lines = [f"план sha256 {grid['plan_sha256'][:12]}…, test: {grid['test']}, единиц в пунктах: {grid['units_total']} "
             f"(кластеров-графов: {grid['clusters_total']}, из них «трудных» единиц: {grid['hard_units']}), "
             f"эпизодов агентов: {grid['episodes_total']}, запусков простых методов: {grid['baseline_runs']}, "
             f"шаблон {grid['template']}, аудит {grid['audit_rule']}",
             f"нет файла канона: {grid['missing_canon_files']}, нет файла эталона: {grid['missing_reference_files']}, "
             f"каноны копий test вне закрытой папки: {grid['test_canons_outside_closed']}", "",
             "| пункт | вариант | агент | единиц | повторов | K | эпизодов |", "|---|---|---|---|---|---|---|"]
    for c in grid["cells"]:
        lines.append(f"| {c['item']} | {c['variant']} | {c['agent_model']} | {c['units']} | {c['repeats']} | "
                     f"{c['k']} | {c['episodes']} |")
    return "\n".join(lines)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def prepare(plan: Plan, run_id: str, *, ctx: RunContext | None = None, socket: str | None = None, lazy: bool = False) -> dict:
    """Зарегистрировать эпизоды плана; вернуть открытый манифест (приватный записан в закрытую папку)."""
    ctx = ctx or RunContext.default()
    check_run_id(run_id)
    is_test = plan.is_test
    dirs = RunDirs.of(ctx, run_id, is_test)
    elements = expand_elements(plan, ctx)
    if not any(i.variants for i in plan.items):
        raise PlanError("в плане нет вариантов агента (variants): нечего регистрировать.")
    dirs.create()
    (dirs.public / "plan.yaml").write_text(plan.text, encoding="utf-8")
    path = ensure_daemon(socket, dirs.public / "daemon.log")
    salt = secrets.token_hex(8)
    entries: list[dict] = []
    registered: list[str] = []
    try:
        n = 0
        for el in elements:
            item, unit = el.item, el.unit
            opaque = ("it-" + hashlib.sha256((salt + unit.unit_id).encode()).hexdigest()[:8]) if is_test else unit.unit_id
            for variant in item.variants:
                v = VARIANTS[variant]
                for agent_model in item.agent_models:
                    for repeat in range(item.repeats):
                        n += 1
                        ep = f"ep{n:04d}"
                        log = dirs.data / "logs" / f"{ep}.jsonl"
                        argv = server_argv(unit.canon_path, feedback=v.feedback, tools=v.tools,
                                           budget=v.budget(item.budget_k), log=log)
                        token = register(path, argv, log.with_suffix(".driver.jsonl"), lazy=lazy)
                        registered.append(token)
                        entries.append({
                            "episode": ep, "token": token, "item": opaque, "variant": variant,
                            "agent_model": agent_model, "repeat": repeat, "k": item.budget_k,
                            "budget": v.budget(item.budget_k), "tools": v.tools, "feedback": v.feedback,
                            "attempt": 1, "plan_item": item.name, "unit": unit.unit_id, "cluster": unit.cluster,
                            "part": item.part, "kind": unit.kind, "canon": str(unit.canon_path), "log": str(log),
                            "driver_log": str(log.with_suffix(".driver.jsonl")),
                        })
    except Exception:
        for token in registered:
            try:
                request(path, {"op": "close", "token": token}, timeout=30)
            except OSError:
                pass
        raise
    head = {
        "run_id": run_id, "version": 1, "family": "B", "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "plan_sha256": plan.sha256, "prompt_template": plan.template, "prompt_sha256": template_sha256(plan.template),
        "audit_rule": plan.audit_rule, "socket": path if path != DEFAULT_SOCKET else DEFAULT_SOCKET,
        "git_commit": _git_commit(), "test": is_test, "episodes_total": len(entries),
    }
    if is_test:
        private = {**head, "episodes": entries}
        (dirs.private / "episodes_private.json").write_text(
            json.dumps(private, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        (dirs.private / "episodes_private.json").chmod(0o600)
        public_keys = ("episode", "token", "item", "variant", "agent_model", "repeat", "k", "budget", "tools",
                       "feedback", "attempt")
        public = {**head, "episodes": [{k: e[k] for k in public_keys} for e in entries]}
    else:
        public = {**head, "episodes": entries}
    (dirs.public / "episodes.json").write_text(json.dumps(public, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return public


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--run-id")
    ap.add_argument("--socket", default=None)
    ap.add_argument("--dry-run", action="store_true", help="только посчитать эпизоды и проверить файлы")
    ap.add_argument("--lazy", action="store_true",
                    help="серверы эпизодов стартуют при первом обращении агента (обязательно для больших прогонов: "
                         "около 150 МБ памяти на сервер)")
    args = ap.parse_args(argv)
    if args.dry_run:
        try:
            print(render_grid(plan_grid(load_plan(args.plan))))
        except (PlanError, OSError, ValueError, KeyError) as exc:
            print(f"prepare --dry-run: {exc}", file=sys.stderr)
            return 1
        return 0
    if not args.run_id:
        ap.error("нужен --run-id (или --dry-run)")
    try:
        manifest = prepare(load_plan(args.plan), args.run_id, socket=args.socket, lazy=args.lazy)
    except (PlanError, OSError, RuntimeError, ValueError) as exc:
        print(f"prepare: {exc}", file=sys.stderr)
        return 1
    print(f"прогон {manifest['run_id']}: эпизодов {manifest['episodes_total']}, сокет {manifest['socket']}, "
          f"промпт {manifest['prompt_template']} {manifest['prompt_sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
