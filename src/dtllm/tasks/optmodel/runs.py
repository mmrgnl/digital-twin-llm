"""Прогон опыта: prepare (эпизоды и порции workflow), progress, rerun, audit (транскрипты), report (точность, D1–D3).

    .venv/bin/python -m dtllm.tasks.optmodel.runs prepare --run-id ID --dataset mamo_complex --items 25 --seed 20261223
    .venv/bin/python -m dtllm.tasks.optmodel.runs progress --run-id ID          # только счётчики, без результатов
    .venv/bin/python -m dtllm.tasks.optmodel.runs rerun --run-id ID --slice K   # эпизоды порции без единой команды агента
    .venv/bin/python -m dtllm.tasks.optmodel.runs audit --run-id ID --transcripts DIR
    .venv/bin/python -m dtllm.tasks.optmodel.runs report --run-id ID

report на test отказывается считать, пока не все эпизоды закончены и не по всем отклонениям аудита есть решение
в audit_decisions.json ({"ep0001": {"valid": true, "flags": 1, "reason": "..."}}, flags: сколько отклонений разобрано).

Условия: `single` (один ответ, код до сдачи не запускается) и `solver` (до RUNS запусков, самопроверка).
Наборы вне TUNE_SETS (test) prepare принимает только с --frozen, после предрегистрации.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import secrets
import sys
from collections import Counter
from importlib.resources import files
from pathlib import Path

from dtllm.core.paths import DERIVED_DIR, REPO_ROOT

from .analysis import summarize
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


def read_manifest(run_id: str) -> dict:
    return json.loads((run_dir(run_id) / "episodes.json").read_text(encoding="utf-8"))


def read_journal(run_id: str) -> list[dict]:
    path = run_dir(run_id) / "journal.jsonl"
    return [json.loads(s) for s in path.read_text(encoding="utf-8").split("\n") if s.strip()] if path.exists() else []


def is_test(episodes: list[dict]) -> bool:
    return any(e["dataset"] not in TUNE_SETS for e in episodes)


def prepare(run_id: str, datasets: list[str], n_items: int | None, seed: int, slices: int, frozen: bool,
            exclude_run: str | None = None) -> list[Path]:
    """exclude_run: не брать задачи, которые уже были в этом прогоне (например, в настройке)."""
    if set(datasets) - set(TUNE_SETS) and not frozen:
        raise ValueError(f"{', '.join(datasets)}: закрытый тест, нужен --frozen после предрегистрации")
    d = run_dir(run_id)
    if d.exists():
        raise ValueError(f"каталог прогона уже есть: {d}")
    rng = random.Random(seed)
    used = {(e["dataset"], e["index"]) for e in read_manifest(exclude_run)["episodes"]} if exclude_run else set()
    pool = {name: [i for i in range(FILES[name][2]) if (name, i) not in used] for name in datasets}
    pairs = [(name, i, c) for name in datasets
             for i in sorted(rng.sample(pool[name], n_items or len(pool[name]))) for c in CONDITIONS]
    rng.shuffle(pairs)
    episodes = [{"episode": f"ep{k:04d}", "token": secrets.token_urlsafe(18).replace("-", "x").replace("_", "y"),
                 "dataset": name, "index": i, "condition": c, "runs": CONDITIONS[c], "slice": k % slices}
                for k, (name, i, c) in enumerate(pairs)]
    d.mkdir(parents=True)
    head = {"run_id": run_id, "seed": seed, "model": MODEL, "effort": EFFORT, "prompt": "v1", "runs": RUNS, "frozen": frozen}
    (d / "episodes.json").write_text(json.dumps(head | {"episodes": episodes}, indent=1) + "\n", encoding="utf-8")
    paths = []
    for k in range(slices):
        p = d / f"workflow_{k}.js"
        p.write_text(workflow_js(f"optmodel-{run_id}-{k}", [e for e in episodes if e["slice"] == k]), encoding="utf-8")
        paths.append(p)
    return paths


def progress(run_id: str) -> dict:
    """Счётчики по порциям: начато (есть команда агента) и сдано. Ответов и чисел программы не показывает."""
    journal = read_journal(run_id)
    started, submitted = {r["episode"] for r in journal}, {r["episode"] for r in journal if r["op"] == "submit"}
    out = {}
    for e in read_manifest(run_id)["episodes"]:
        c = out.setdefault(e.get("slice", 0), Counter())
        c["total"] += 1
        c["started"] += e["episode"] in started
        c["submitted"] += e["episode"] in submitted
    return {k: dict(out[k]) for k in sorted(out)}


def rerun(run_id: str, slice_: int) -> Path | None:
    """Скрипт для эпизодов порции, где агент не отдал ни одной команды (сбой среды). Остальные не перезапускаются."""
    started = {r["episode"] for r in read_journal(run_id)}
    left = [e for e in read_manifest(run_id)["episodes"] if e.get("slice", 0) == slice_ and e["episode"] not in started]
    if not left:
        return None
    d = run_dir(run_id)
    n = len(list(d.glob(f"workflow_{slice_}_rerun*.js"))) + 1
    path = d / f"workflow_{slice_}_rerun{n}.js"
    path.write_text(workflow_js(f"optmodel-{run_id}-{slice_}-rerun{n}", left), encoding="utf-8")
    return path


def check_command(command: str, token: str) -> str | None:
    """None, если команда ровно в форме из промпта, иначе data. Без кавычек у <<PY оболочка подставляет $(...)."""
    call = re.escape(f"{CALL} {token}")
    if re.fullmatch(rf"\s*{call} problem\s*", command):
        return None
    if re.fullmatch(rf"\s*{call} (run|submit) <<\s*(['\"])(\w+)\2\n.*?\n\3\s*", command, re.DOTALL):
        body = command.split("\n")
        tag = re.search(r"<<\s*['\"]?(\w+)", body[0]).group(1)
        return None if [x.strip() for x in body[1:]].count(tag) == 1 else "data"
    return "data"


def audit(run_id: str, transcripts: Path) -> dict:
    episodes = {e["token"]: e for e in read_manifest(run_id)["episodes"]}
    out, unmatched = {}, []
    for path in sorted(transcripts.rglob("agent-*.jsonl")):
        recs, broken = [], False
        for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
            try:
                recs += [json.loads(line)] if line.strip() else []
            except json.JSONDecodeError:              # обрыв записи
                broken = True
        # эпизод узнаём по заданию (до первого ответа модели): дальше в тексте могут встретиться чужие токены
        first = next((i for i, r in enumerate(recs) if r.get("type") == "assistant"), len(recs))
        head = json.dumps([r for r in recs[:first] if r.get("type") == "user"], ensure_ascii=False)
        own = [t for t in episodes if f"{CALL} {t}" in head]
        if len(own) != 1:
            unmatched.append(path.name)
            continue
        flags, models, usage, times, chat = [], Counter(), {}, [], []
        if broken:
            flags.append({"kind": "broken", "tool": "", "input": "в транскрипте есть нечитаемая строка"})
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
        if set(models) - {MODEL, "<synthetic>"}:
            flags.append({"kind": "model", "tool": "", "input": json.dumps(dict(models))})
        name = episodes[own[0]]["episode"]
        prev = out.get(name)                          # перезапуск после сбоя среды: складываем обе попытки
        times = [t for t in times if t] + ([prev["start"], prev["end"]] if prev and prev["start"] else [])
        out[name] = {"transcript": (prev["transcript"] if prev else []) + [path.name],
                     "flags": (prev["flags"] if prev else []) + flags,
                     "models": dict(models + Counter(prev["models"] if prev else {})),
                     "chat": (prev["chat"] if prev else []) + chat,
                     "start": min(times, default=None), "end": max(times, default=None),
                     **{k: sum(u.get(k) or 0 for u in usage.values()) + (prev[k] if prev else 0) for k in keys}}
    report = {"episodes": out, "unmatched": unmatched, "journal_records": len(read_journal(run_id)),
              "missing": sorted(e["episode"] for e in episodes.values() if e["episode"] not in out)}
    (run_dir(run_id) / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report


def check_complete(run_id: str, episodes: list[dict]) -> set[str]:
    """Допуск к результатам test: все транскрипты есть, по всем отклонениям принято решение. Вернёт недействительные."""
    d = run_dir(run_id)
    if not (d / "audit.json").exists():
        raise ValueError("сначала audit")
    a = json.loads((d / "audit.json").read_text(encoding="utf-8"))
    submitted = {r["episode"] for r in read_journal(run_id) if r["op"] == "submit"}
    missing = [e["episode"] for e in episodes if e["episode"] not in a["episodes"]]
    closed_path, decisions_path = d / "closed.json", d / "audit_decisions.json"
    closed = json.loads(closed_path.read_text(encoding="utf-8")) if closed_path.exists() else {}
    open_ = [e["episode"] for e in episodes if e["episode"] not in submitted and e["episode"] not in closed]
    decisions = json.loads(decisions_path.read_text(encoding="utf-8")) if decisions_path.exists() else {}
    # решение действует только на то число отклонений, которое видел разбиравший
    undecided = [k for k, v in a["episodes"].items() if v["flags"] and decisions.get(k, {}).get("flags") != len(v["flags"])]
    undecided += [name for name in a["unmatched"] if name not in closed]
    if a["journal_records"] != len(read_journal(run_id)):
        raise ValueError("после audit журнал изменился, повторите audit")
    if missing or open_ or undecided:
        raise ValueError(f"рано: без транскрипта {len(missing)}, не сдано и не закрыто {len(open_)}, "
                         f"отклонений без решения {len(undecided)}: {(missing + open_ + undecided)[:10]}")
    return {k for k, v in decisions.items() if not v["valid"]}


def report(run_id: str) -> list[dict]:
    d = run_dir(run_id)
    manifest = read_manifest(run_id)
    episodes = manifest["episodes"]
    invalid = check_complete(run_id, episodes) if manifest.get("frozen") or is_test(episodes) else set()
    journal = read_journal(run_id)
    submit = {r["episode"]: r for r in journal if r["op"] == "submit"}
    runs = Counter(r["episode"] for r in journal if r["op"] == "run")
    gold = {name: answers(name) for name in {e["dataset"] for e in episodes}}
    rows = []
    for e in episodes:
        s, expected = submit.get(e["episode"]), gold[e["dataset"]][e["index"]]
        said_none = bool(s) and (s["objective"] or "").lower() == "none"
        finished = bool(s) and s["exit_code"] == 0 and not s["timed_out"]      # сбой программы: ответа нет
        said_none = said_none and finished
        got = parse_number(s["objective"]) if finished and s["objective"] else None
        answered = got is not None or said_none
        valid = e["episode"] not in invalid
        rows.append({k: e[k] for k in ("episode", "dataset", "index", "condition")} | {
            "submitted": bool(s), "answered": answered, "got": got, "expected": expected, "runs": runs[e["episode"]],
            "valid": valid, "raw": {str(t): answered and correct(got, expected, t) for t in TOLERANCES},
            "correct": {str(t): valid and answered and correct(got, expected, t) for t in TOLERANCES}})
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {c: sub.add_parser(c) for c in ("prepare", "progress", "rerun", "audit", "report")}
    for q in p.values():
        q.add_argument("--run-id", required=True)
    p["prepare"].add_argument("--dataset", required=True, nargs="+", choices=FILES)
    p["prepare"].add_argument("--items", type=int, default=None)
    p["prepare"].add_argument("--seed", type=int, required=True)
    p["prepare"].add_argument("--slices", type=int, default=2)
    p["prepare"].add_argument("--frozen", action="store_true")
    p["prepare"].add_argument("--exclude-run", default=None)
    p["rerun"].add_argument("--slice", type=int, required=True)
    p["audit"].add_argument("--transcripts", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        for path in prepare(a.run_id, a.dataset, a.items, a.seed, a.slices, a.frozen, a.exclude_run):
            print(path)
    elif a.cmd == "progress":
        for k, c in progress(a.run_id).items():
            print(f"порция {k}: " + ", ".join(f"{n} {v}" for n, v in c.items()))
    elif a.cmd == "rerun":
        print(rerun(a.run_id, a.slice) or "перезапускать нечего")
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
        if is_test(rows):
            result = summarize(rows)
            (run_dir(a.run_id) / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n",
                                                             encoding="utf-8")
            print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
