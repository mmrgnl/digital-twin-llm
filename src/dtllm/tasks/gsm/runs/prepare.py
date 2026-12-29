"""Подготовка прогона агентов: демон эпизодов, регистрация эпизодов, манифест.

    .venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/<план>.yaml --run-id ID [--socket PATH]
    .venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/<план>.yaml --dry-run

`--dry-run` ничего не регистрирует и не создаёт (ни демона, ни каталогов): считает эпизоды по ячейкам сетки,
проверяет, что файлы канонов и эталонов единиц на месте, и печатает только числа эпизодов и единиц
(для test без id копий, без путей и без значений эталонов).

Поднимает демон эпизодов на сокете (если не запущен), регистрирует по эпизоду на каждую
комбинацию «единица × вариант × модель агента × повтор × модель оценки» (`episode_register`) и
пишет манифест.
- tune/validation/control: `derived/experiments/gsm/<run_id>/episodes.json` со всеми полями (токен,
  единица, вариант, модель агента, повтор, модель оценки, путь журнала).
- test: в `derived/...` только токены, варианты, модели агентов, повторы, бюджет и непрозрачные id
  элементов (модель оценки и единица не указываются); отображение токен -> единица, канон, модель
  оценки и пути журналов только в `<closed>/runs/<run_id>/episodes_private.json`.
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
import time
from dataclasses import dataclass
from pathlib import Path

from dtllm.core.episodes.ctl import register
from dtllm.core.episodes.protocol import DEFAULT_SOCKET, request, socket_path
from dtllm.tasks.gsm.mcp_command import server_argv
from dtllm.tasks.gsm.paths import REPO_ROOT
from dtllm.tasks.gsm.search import STOCHASTIC
from dtllm.tasks.gsm.split.layout import Layout

from .plan import Plan, PlanError, PlanItem, RunDirs, check_run_id, load_plan
from .prompt import template_sha256
from .units import split_yaml_for_wave, UnitRef, list_units, unit_reference
from .variants import VARIANTS


@dataclass(frozen=True)
class Element:
    item: PlanItem
    ref: UnitRef


def expand_elements(plan: Plan, layout: Layout, split_yaml: Path | None = None) -> list[Element]:
    """Элементы плана: единицы каждого пункта с эталонами (для test эталоны читаются из закрытой папки)."""
    out: list[Element] = []
    for item in plan.items:
        kind = item.units if isinstance(item.units, str) else "all"
        units = list_units(item.part, layout, kind=kind, clusters=list(item.clusters) if item.clusters else None,
                           split_yaml=split_yaml)
        if not isinstance(item.units, str):
            wanted = set(item.units)
            known = {u.unit_id for u in units}
            if wanted - known:
                raise PlanError(f"{item.name}: единицы {sorted(wanted - known)} не входят в часть {item.part}.")
            units = [u for u in units if u.unit_id in wanted]
        if not units:
            raise PlanError(f"{item.name}: нет единиц.")
        out += [Element(item, unit_reference(u, layout)) for u in units]
    return out


def eval_models_of(item: PlanItem, ref: UnitRef) -> tuple[str, ...]:
    return ref.eval_models() if item.eval_models == "auto" else tuple(item.eval_models)


def plan_grid(plan: Plan, layout: Layout | None = None, split_yaml: Path | None = None) -> dict:
    """Сетка плана без регистрации: число эпизодов по ячейкам (пункт × вариант × модель агента × модель
    оценки), число единиц, проверка файлов. Только агрегаты: id копий, пути и значения эталонов не возвращаются.

    Для test проверяется ещё, что каноны копий лежат в закрытой папке (`layout.closed`), а не в `derived/`.
    """
    layout = layout or Layout.for_wave(plan.wave)
    split_yaml = split_yaml or split_yaml_for_wave(plan.wave)
    elements = expand_elements(plan, layout, split_yaml)   # читает эталоны (для test только из закрытой папки)
    cells: dict[tuple, dict] = {}
    missing = 0
    outside_closed = 0
    for el in elements:
        item, ref = el.item, el.ref
        if not ref.unit.canon_path.exists():
            missing += 1
        if item.part == "test" and ref.unit.kind == "copy" and layout.closed not in ref.unit.canon_path.parents:
            outside_closed += 1
        for model in eval_models_of(item, ref):
            for variant in item.variants:
                for agent_model in item.agent_models:
                    c = cells.setdefault((item.name, variant, agent_model, model), {
                        "item": item.name, "part": item.part, "cost_info": item.cost_info, "variant": variant, "agent_model": agent_model,
                        "eval_model": model, "units": 0, "repeats": item.repeats, "k": item.budget_k, "episodes": 0})
                    c["units"] += 1
                    c["episodes"] += item.repeats
    baseline_runs = 0
    for el in elements:
        item = el.item
        if not item.baseline_methods:
            continue
        for _ in eval_models_of(item, el.ref):
            for m in item.baseline_methods:
                baseline_runs += len(item.baseline_seeds) if m in STOCHASTIC else 1
    units = {(e.item.name, e.ref.unit.unit_id) for e in elements}
    return {
        "plan_sha256": plan.sha256, "test": plan.is_test, "template": plan.template, "audit_rule": plan.audit_rule,
        "cells": list(cells.values()),
        "episodes_total": sum(c["episodes"] for c in cells.values()),
        "units_total": len(units),
        "h2_selected_units": sum(1 for e in elements if e.ref.h2_selected),
        "baseline_runs": baseline_runs, "missing_canon_files": missing, "test_canons_outside_closed": outside_closed,
    }


def render_grid(grid: dict) -> str:
    lines = [f"план sha256 {grid['plan_sha256'][:12]}…, test: {grid['test']}, единиц в пунктах: {grid['units_total']} "
             f"(из них h2_selected: {grid['h2_selected_units']}), эпизодов агентов: {grid['episodes_total']}, "
             f"запусков простых методов: {grid['baseline_runs']}, шаблон {grid['template']}, аудит {grid['audit_rule']}",
             f"нет файла канона: {grid['missing_canon_files']}, каноны копий test вне закрытой папки: "
             f"{grid['test_canons_outside_closed']}", "",
             "| пункт | вариант | стоимость | агент | оценка | единиц | повторов | K | эпизодов |", "|---|---|---|---|---|---|---|---|---|"]
    for c in grid["cells"]:
        lines.append(f"| {c['item']} | {c['variant']} | {c['cost_info']} | {c['agent_model']} | {c['eval_model']} | {c['units']} | "
                     f"{c['repeats']} | {c['k']} | {c['episodes']} |")
    return "\n".join(lines)


def ensure_daemon(socket: str | None, log: Path | None = None, wait: float = 20.0) -> str:
    """Демон эпизодов на сокете: если не отвечает, запустить отдельным процессом (переживает prepare)."""
    path = socket_path(socket)
    try:
        if request(path, {"op": "ping"}, timeout=3).get("ok"):
            return path
    except OSError:
        pass
    out = log.open("ab") if log else subprocess.DEVNULL
    subprocess.Popen([sys.executable, "-m", "dtllm.core.episodes.daemon", "--socket", path], stdout=out, stderr=out,
                     start_new_session=True, cwd=REPO_ROOT)
    deadline = time.time() + wait
    while time.time() < deadline:
        try:
            if request(path, {"op": "ping"}, timeout=3).get("ok"):
                return path
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"демон эпизодов не запустился на {path}")


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def prepare(plan: Plan, run_id: str, *, layout: Layout | None = None, socket: str | None = None,
            split_yaml: Path | None = None, lazy: bool = False) -> dict:
    """Зарегистрировать эпизоды плана; вернуть открытый манифест (приватный записан в закрытую папку)."""
    layout = layout or Layout.for_wave(plan.wave)
    split_yaml = split_yaml or split_yaml_for_wave(plan.wave)
    check_run_id(run_id)
    is_test = plan.is_test
    dirs = RunDirs.of(layout, run_id, is_test)
    elements = expand_elements(plan, layout, split_yaml)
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
            item, ref = el.item, el.ref
            opaque = "it-" + hashlib.sha256((salt + ref.unit.unit_id).encode()).hexdigest()[:8] if is_test else ref.unit.unit_id
            for model in eval_models_of(item, ref):
                for variant in item.variants:
                    v = VARIANTS[variant]
                    for agent_model in item.agent_models:
                        for repeat in range(item.repeats):
                            n += 1
                            ep = f"ep{n:04d}"
                            log = dirs.data / "logs" / f"{ep}.jsonl"
                            canon = ref.unit.canon_path
                            argv = server_argv(canon, model=model, feedback=v.feedback, tools=v.tools,
                                               budget=v.budget(item.budget_k), log=log,
                                               cost_info=item.cost_info)
                            token = register(path, argv, log.with_suffix(".driver.jsonl"), lazy=lazy)
                            registered.append(token)
                            entries.append({
                                "episode": ep, "token": token, "item": opaque, "variant": variant,
                                "agent_model": agent_model, "repeat": repeat, "k": item.budget_k,
                                "budget": v.budget(item.budget_k), "tools": v.tools, "feedback": v.feedback,
                                "cost_info": item.cost_info, "attempt": 1, "plan_item": item.name, "unit": ref.unit.unit_id,
                                "cluster": ref.unit.cluster, "part": item.part, "kind": ref.unit.kind,
                                "eval_model": model, "canon": str(canon), "log": str(log),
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
        "run_id": run_id, "version": 1, "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "plan_sha256": plan.sha256, "prompt_template": plan.template, "prompt_sha256": template_sha256(plan.template),
        "audit_rule": plan.audit_rule,
        "socket": path if path != DEFAULT_SOCKET else DEFAULT_SOCKET, "git_commit": _git_commit(),
        "test": is_test, "episodes_total": len(entries),
    }
    if is_test:
        private = {**head, "episodes": entries}
        (dirs.private / "episodes_private.json").write_text(
            json.dumps(private, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        (dirs.private / "episodes_private.json").chmod(0o600)
        public_keys = ("episode", "token", "item", "variant", "agent_model", "repeat", "k", "budget", "tools",
                       "feedback", "attempt")
        # cost_info (A-v2) попадает в открытый манифест test только у скрытой стоимости: манифест A-v1 прежний
        public = {**head, "episodes": [
            {**{k: e[k] for k in public_keys}, **({"cost_info": e["cost_info"]} if e["cost_info"] != "full" else {})}
            for e in entries]}
    else:
        public = {**head, "episodes": entries}
    (dirs.public / "episodes.json").write_text(json.dumps(public, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return public


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--run-id")
    ap.add_argument("--socket", default=None)
    ap.add_argument("--dry-run", action="store_true", help="только посчитать эпизоды и проверить файлы, ничего не регистрировать")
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
