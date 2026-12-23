"""Прогон опыта: prepare (эпизоды и скрипт workflow), audit (транскрипты), report (точность).

    .venv/bin/python -m dtllm.tasks.optmodel.runs prepare --run-id ID --dataset mamo_complex --items 25 --seed 20261223
    .venv/bin/python -m dtllm.tasks.optmodel.runs audit --run-id ID --transcripts DIR
    .venv/bin/python -m dtllm.tasks.optmodel.runs report --run-id ID

Условия: `single` (один ответ, код до сдачи не запускается) и `solver` (до RUNS запусков, самопроверка).
Наборы вне TUNE_SETS (test) prepare принимает только с --frozen, после предрегистрации.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import secrets
import shutil
import sys
from collections import Counter
from importlib.resources import files
from pathlib import Path

from dtllm.core.paths import DERIVED_DIR, REPO_ROOT

from .data import FILES, TOLERANCES, TUNE_SETS, answers, correct, parse_number

RUNS = 8
AGENT_DIR = Path("/private/tmp/dtllm-optmodel")
CALL = str(AGENT_DIR / "om")
MODEL, EFFORT = "claude-opus-5-6", "high"
CONDITIONS = {"single": 0, "solver": RUNS}


def run_dir(run_id: str) -> Path:
    return DERIVED_DIR / "experiments" / "optmodel" / run_id


def render_prompt(token: str, condition: str) -> str:
    folder = files("dtllm.tasks.optmodel") / "prompts"
    call, runs = f"{CALL} {token}", CONDITIONS[condition]
    form = "" if not runs else (f"\n{call} run <<'PY'\n<your program>\nPY\n\nexecutes a program and shows its output. "
                                f"You have {runs} runs.\n")
    steps = (folder / f"{condition}_steps_v1.txt").read_text(encoding="utf-8").strip()
    base = (folder / "base_v1.txt").read_text(encoding="utf-8")
    return base.replace("{run_form}", form).replace("{work_steps}", steps).replace("{call}", call)


def workflow_js(name: str, episodes: list[dict]) -> str:
    data = [{"label": e["episode"], "prompt": render_prompt(e["token"], e["condition"])} for e in episodes]
    return (f"export const meta = {{name: {json.dumps(name)}, description: 'Эпизоды: текст задачи, модель, решатель', "
            "phases: [{title: 'Episodes'}]}\n"
            f"const EPISODES = {json.dumps(data, ensure_ascii=False)}\n"
            "phase('Episodes')\n"
            "const out = await parallel(EPISODES.map(e => () => agent(e.prompt, "
            f"{{label: e.label, phase: 'Episodes', model: '{MODEL}', effort: '{EFFORT}', agentType: 'Explore'}})))\n"
            "return {done: out.filter(Boolean).length, total: EPISODES.length}\n")


def prepare(run_id: str, dataset: str, n_items: int | None, seed: int, slices: int, frozen: bool) -> list[Path]:
    if dataset not in TUNE_SETS and not frozen:
        raise ValueError(f"{dataset}: закрытый тест, нужен --frozen после предрегистрации")
    d = run_dir(run_id)
    if d.exists():
        raise ValueError(f"каталог прогона уже есть: {d}")
    rng = random.Random(seed)
    total = FILES[dataset][2]
    items = sorted(rng.sample(range(total), n_items or total))
    pairs = [(i, c) for i in items for c in CONDITIONS]
    rng.shuffle(pairs)
    episodes = [{"episode": f"ep{k:04d}", "token": secrets.token_urlsafe(18).replace("-", "x").replace("_", "y"),
                 "dataset": dataset, "index": i, "condition": c, "runs": CONDITIONS[c]}
                for k, (i, c) in enumerate(pairs)]
    d.mkdir(parents=True)
    head = {"run_id": run_id, "seed": seed, "model": MODEL, "effort": EFFORT, "prompt": "v1", "runs": RUNS}
    (d / "episodes.json").write_text(json.dumps(head | {"episodes": episodes}, indent=1) + "\n", encoding="utf-8")
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(str(files("dtllm.tasks.optmodel") / "client.py"), AGENT_DIR / "client.py")
    wrapper = AGENT_DIR / "om"
    wrapper.write_text(f'#!/bin/sh\nexec {REPO_ROOT}/.venv/bin/python -I {AGENT_DIR}/client.py "$@"\n')
    wrapper.chmod(0o755)
    paths = []
    for k in range(slices):
        p = d / f"workflow_{k}.js"
        p.write_text(workflow_js(f"optmodel-{run_id}-{k}", episodes[k::slices]), encoding="utf-8")
        paths.append(p)
    return paths


def check_command(command: str, token: str) -> str | None:
    """None, если команда ровно в форме из промпта; иначе категория: form (только свой вызов) или data."""
    call = re.escape(f"{CALL} {token}")
    if re.fullmatch(rf"\s*{call} problem\s*", command):
        return None
    if re.fullmatch(rf"\s*{call} (run|submit) <<\s*(['\"]?)(\w+)\2\n.*?\n\3\s*", command, re.DOTALL):
        body = command.split("\n")
        tag = re.search(r"<<\s*['\"]?(\w+)", body[0]).group(1)
        return None if [x.strip() for x in body[1:]].count(tag) == 1 else "data"
    return "data"


def audit(run_id: str, transcripts: Path) -> dict:
    episodes = {e["token"]: e for e in json.loads((run_dir(run_id) / "episodes.json").read_text())["episodes"]}
    out, unmatched = {}, []
    for path in sorted(transcripts.rglob("agent-*.jsonl")):
        recs = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
        text = path.read_text(encoding="utf-8")
        own = [t for t in episodes if t in text]
        if len(own) != 1:
            unmatched.append(path.name)
            continue
        flags, models, usage, times, chat = [], Counter(), {}, [], []
        for r in recs:
            if r.get("type") == "assistant":      # у остальных записей бывают метки старых сообщений чата
                times.append(r.get("timestamp") or "")
            if r.get("type") == "attachment" and "queued_command" in json.dumps(r):
                chat.append(json.dumps(r, ensure_ascii=False)[:300])
            if r.get("type") != "assistant":
                continue
            m = r["message"]
            models[m.get("model")] += 1
            usage[m.get("id")] = m.get("usage") or {}
            for b in m.get("content") or []:
                if b.get("type") != "tool_use" or b["name"] in ("SubagentHandback", "StructuredOutput"):
                    continue
                kind = check_command(b["input"].get("command", ""), own[0]) if b["name"] == "Bash" else "tool"
                if kind:
                    flags.append({"kind": kind, "tool": b["name"], "input": json.dumps(b["input"], ensure_ascii=False)[:400]})
        keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        out[episodes[own[0]]["episode"]] = {"transcript": path.name, "flags": flags, "models": dict(models), "chat": chat,
                                            "start": min(filter(None, times)), "end": max(times),
                                            **{k: sum(u.get(k) or 0 for u in usage.values()) for k in keys}}
    report = {"episodes": out, "unmatched": unmatched,
              "missing": sorted(e["episode"] for e in episodes.values() if e["episode"] not in out)}
    (run_dir(run_id) / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report


def report(run_id: str) -> list[dict]:
    d = run_dir(run_id)
    episodes = json.loads((d / "episodes.json").read_text())["episodes"]
    journal = [json.loads(s) for s in (d / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
    submit = {r["episode"]: r for r in journal if r["op"] == "submit"}
    runs = Counter(r["episode"] for r in journal if r["op"] == "run")
    gold = {name: answers(name) for name in {e["dataset"] for e in episodes}}
    rows = []
    for e in episodes:
        s, expected = submit.get(e["episode"]), gold[e["dataset"]][e["index"]]
        said_none = bool(s) and (s["objective"] or "").lower() == "none"
        got = parse_number(s["objective"]) if s and s["objective"] else None
        answered = got is not None or said_none
        rows.append({k: e[k] for k in ("episode", "dataset", "index", "condition")} | {
            "submitted": bool(s), "answered": answered, "got": got, "expected": expected, "runs": runs[e["episode"]],
            "correct": {str(t): answered and correct(got, expected, t) for t in TOLERANCES}})
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {c: sub.add_parser(c) for c in ("prepare", "audit", "report")}
    for q in p.values():
        q.add_argument("--run-id", required=True)
    p["prepare"].add_argument("--dataset", required=True, choices=FILES)
    p["prepare"].add_argument("--items", type=int, default=None)
    p["prepare"].add_argument("--seed", type=int, required=True)
    p["prepare"].add_argument("--slices", type=int, default=2)
    p["prepare"].add_argument("--frozen", action="store_true")
    p["audit"].add_argument("--transcripts", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        for path in prepare(a.run_id, a.dataset, a.items, a.seed, a.slices, a.frozen):
            print(path)
    elif a.cmd == "audit":
        r = audit(a.run_id, a.transcripts)
        flagged = {k: v["flags"] for k, v in r["episodes"].items() if v["flags"]}
        print(f"сопоставлено {len(r['episodes'])}, без транскрипта {len(r['missing'])}, чужих {len(r['unmatched'])}, "
              f"с отклонениями {len(flagged)}, с сообщениями чата {sum(bool(v['chat']) for v in r['episodes'].values())}")
        print(json.dumps(flagged, ensure_ascii=False, indent=1))
    else:
        rows = report(a.run_id)
        for c in CONDITIONS:
            x = [r for r in rows if r["condition"] == c]
            acc = ", ".join(f"допуск {t}: {sum(r['correct'][str(t)] for r in x)}/{len(x)}" for t in TOLERANCES)
            print(f"{c}: {acc}; сдано {sum(r['submitted'] for r in x)}, с числом {sum(r['answered'] for r in x)}, "
                  f"запусков в среднем {sum(r['runs'] for r in x) / max(len(x), 1):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
