"""Токены и время эпизодов агента B по транскриптам (показатели L4).

    .venv/bin/python -m dtllm.tasks.salbp.runs.episode_stats --transcripts DIR --run-id ID [--audit audit.json]

Разбор транскрипта и журнала сервера берётся из `dtllm.tasks.gsm.runs.episode_stats` (одинаковый формат); здесь
только привязка к каталогу прогона B. Результат: `episode_stats.json` в каталоге данных прогона (для test закрытая
папка); читает `analysis_report`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dtllm.tasks.gsm.runs.episode_stats import server_calls, transcript_usage

from .collect import read_manifest
from .units import RunContext


def build_stats(run_id: str, transcripts: Path, audit_name: str = "audit.json", ctx: RunContext | None = None) -> tuple[dict, Path]:
    ctx = ctx or RunContext.default()
    head, dirs, episodes = read_manifest(ctx, run_id)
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
                             "agent_model": e.get("agent_model"), **transcript_usage(Path(transcripts) / a["transcript"]),
                             "charged_calls": charged, "free_calls": free, "audit_invalid": tok in invalid,
                             "transcript": a["transcript"]}
    target = dirs.data / "episode_stats.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if head.get("test"):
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
