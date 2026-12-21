"""Токены и время эпизодов агента по транскриптам (показатели L4).

    .venv/bin/python -m dtllm.tasks.gsm.runs.episode_stats --transcripts DIR --run-id ID [--audit audit.json]

Сопоставление транскрипта и эпизода берётся из отчёта аудита (`transcripts[].own_token`, `.transcript`). Для каждого
эпизода: токены (вход, вывод, создание и чтение кеша; по последнему usage каждого сообщения), число ходов и вызовов
инструментов, длительность по меткам времени транскрипта, число платных и бесплатных вызовов по журналу сервера.
Результат: `episode_stats.json` в каталоге данных прогона (для test закрытая папка); читает `analysis_report`.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path


def _ts(s: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))


def transcript_usage(path: Path) -> dict:
    seen: dict[str, dict] = {}
    calls = bash = 0
    times = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("timestamp"):
            times.append(_ts(r["timestamp"]))
        if r.get("type") != "assistant":
            continue
        m = r["message"]
        seen[m.get("id") or r["uuid"]] = m.get("usage") or {}
        for b in m.get("content") or []:
            if isinstance(b, dict) and b.get("type") == "tool_use":
                calls += 1
                bash += b.get("name") == "Bash"

    def total(k: str) -> int:
        return sum(u.get(k, 0) or 0 for u in seen.values())

    return {"input": total("input_tokens"), "output": total("output_tokens"),
            "cache_create": total("cache_creation_input_tokens"), "cache_read": total("cache_read_input_tokens"),
            "turns": len(seen), "tool_calls": calls, "bash_calls": bash,
            "seconds": (max(times) - min(times)).total_seconds() if times else 0.0}


def server_calls(log: Path) -> tuple[int, int]:
    charged = free = 0
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            x = json.loads(line) if line.strip() else {}
            if x.get("event") == "call":
                if x.get("charged"):
                    charged += 1
                else:
                    free += 1
    return charged, free


def build_stats(run_id: str, transcripts: Path, audit_name: str = "audit.json", layout=None) -> tuple[dict, Path]:
    from dtllm.tasks.gsm.runs.plan import RunDirs
    from dtllm.tasks.gsm.split.layout import Layout
    layout = layout or Layout.default()
    head = json.loads((layout.derived / "experiments" / "gsm" / run_id / "episodes.json").read_text(encoding="utf-8"))
    is_test = bool(head.get("test"))
    dirs = RunDirs.of(layout, run_id, is_test)
    episodes = json.loads((dirs.private / "episodes_private.json").read_text(encoding="utf-8"))["episodes"] if is_test \
        else head["episodes"]
    by_token = {e["token"]: e for e in episodes}
    audit = json.loads((dirs.public / audit_name).read_text(encoding="utf-8"))
    invalid = set(audit.get("invalid_tokens") or {})
    out: dict[str, dict] = {}
    for a in audit["transcripts"]:
        tok = a.get("own_token")
        if not tok or tok not in by_token:
            continue
        e = by_token[tok]
        charged, free = server_calls(dirs.data / "logs" / f"{e['episode']}.jsonl")
        out[e["episode"]] = {"episode": e["episode"], "unit": e["unit"], "variant": e.get("variant"),
                             "agent_model": e.get("agent_model"), "eval_model": e.get("eval_model"),
                             **transcript_usage(Path(transcripts) / a["transcript"]),
                             "charged_calls": charged, "free_calls": free,
                             "audit_invalid": tok in invalid, "transcript": a["transcript"]}
    target = dirs.data / "episode_stats.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if is_test:
        target.chmod(0o600)
    return out, target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcripts", required=True, type=Path)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--audit", default="audit.json")
    args = ap.parse_args(argv)
    out, target = build_stats(args.run_id, args.transcripts, args.audit)
    print(f"эпизодов со статистикой: {len(out)}; файл: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
