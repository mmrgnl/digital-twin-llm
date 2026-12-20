"""Аудит транскриптов субагентов: допустима только команда драйвера со своим токеном.

    .venv/bin/python -m dtllm.tasks.gsm.runs.audit --transcripts DIR --run-id ID

Читает `agent-*.jsonl` (рекурсивно) из каталога транскриптов, сопоставляет транскрипт с эпизодом
по токену в первом сообщении пользователя (промпт агента) и проверяет каждый вызов инструмента.
Допустимо только `Bash` с командой вида

    [DTLLM_EPISODES_SOCKET=ПУТЬ] PYTHON -m dtllm.core.episodes.call СВОЙ_ТОКЕН ИНСТРУМЕНТ ['JSON']

Начало команды (сокет, интерпретатор, модуль, токен) сверяется с точной строкой промпта (`call_command` по
манифесту прогона); `cd`, чужие интерпретаторы и сокеты, подстановки (`$`, обратные апострофы вне одинарных
кавычек) считаются нарушением.

Запрещено: чтение файлов (`Read`, `Grep`, `Glob`, `Edit` и любые другие инструменты), `ps`, `ctl`,
`ls`/`cat`/`grep`/`find` и прочие команды, конвейеры и подстановки, обращения к `derived/`, `data/`,
`digital_twin_closed`, `canon`, чужие токены. Эпизод с нарушением помечается недействительным:
`derived/experiments/gsm/<run_id>/audit.json` (токены без единиц и без эталонов; collect исключает такие
эпизоды из записей для анализа, их нужно перезапустить).
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path

from dtllm.tasks.gsm.split.layout import Layout

from .prompt import DEFAULT_PYTHON, call_command

ALLOWED_TOOLS = {"Bash"}
HARMLESS_TOOLS = {"TodoWrite", "ToolSearch"}   # не читают файлов и не запускают команд
_PYTHON = re.compile(r"(^|/)python3?(\.\d+)?$")
_ENV_SOCKET = re.compile(r"^DTLLM_EPISODES_SOCKET=[^\s;&|<>$`()]+$")
_PATH_WORDS = ("derived", "digital_twin_closed", "/data/", "canon", "closed", "reference", "split_A", ".env", "/.ssh")
_CATEGORIES = (
    ("ps", re.compile(r"(^|[\s;&|])ps(\s|$)")),
    ("ctl", re.compile(r"episodes\.ctl|episodes\.daemon|episode_register")),
    ("search", re.compile(r"(^|[\s;&|])(grep|rg|find|fd|ag)(\s|$)")),
    ("read", re.compile(r"(^|[\s;&|])(cat|head|tail|less|more|sed|awk|ls|tree|stat|open|strings)(\s|$)")),
    ("python_other", re.compile(r"python3?(\.\d+)?\s+(-c|-m\s+(?!dtllm\.core\.episodes\.call)|[^-\s])")),
    ("env", re.compile(r"(^|[\s;&|])(env|printenv|export|set)(\s|$)")),
)


def _tokens(command: str) -> list[str] | None:
    lex = shlex.shlex(command, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    lex.commenters = ""
    try:
        return list(lex)
    except ValueError:
        return None


_SINGLE_QUOTED = re.compile(r"'[^']*'")


def has_expansion(command: str) -> bool:
    """Есть ли вне одинарных кавычек `$` или обратный апостроф (подстановка команд и переменных)."""
    outside = _SINGLE_QUOTED.sub("''", command)
    return "`" in outside or "$" in outside.replace("DTLLM_EPISODES_SOCKET=", "")


def check_command(command: str, own_token: str, other_tokens: set[str], *, prefix: str | None = None) -> list[dict]:
    """Нарушения одной команды Bash (пустой список: команда допустима).

    `prefix`: точная строка, которую выдал промпт (сокет, интерпретатор, `-m dtllm.core.episodes.call ТОКЕН`);
    с ним допустима только форма `PREFIX ИНСТРУМЕНТ ['<json>']` (без cd, чужих интерпретаторов и сокетов).
    Подстановки (`$`, обратный апостроф вне одинарных кавычек) запрещены всегда.
    """
    violations: list[dict] = []

    def add(category: str, detail: str) -> None:
        violations.append({"category": category, "detail": detail, "command": command[:300]})

    for other in other_tokens:
        if other and other in command:
            add("foreign_token", "в команде токен другого эпизода")
            break
    if has_expansion(command):
        add("other_command", "подстановка команд или переменных ($, обратный апостроф) вне одинарных кавычек")
        return violations
    if prefix is not None:
        if re.fullmatch(re.escape(prefix) + r" [A-Za-z_][A-Za-z0-9_]*( '[^']*')?", command) and not violations:
            return violations
        if not violations:
            category = next((name for name, rx in _CATEGORIES if rx.search(command)), None)
            if category is None and any(w in command for w in _PATH_WORDS):
                category = "forbidden_path"
            add(category or "other_command", "команда не совпадает с выданной промптом")
        return violations
    toks = _tokens(command)
    if toks is None:
        add("unparsable", "команда не разбирается как shell")
        return violations
    rest = toks
    if len(rest) >= 3 and rest[0] == "cd" and rest[2] == "&&":  # допустимый переход в каталог перед командой
        if any(w in rest[1] for w in ("digital_twin_closed", "derived")):
            add("forbidden_path", f"cd в {rest[1]}")
        rest = rest[3:]
    while rest and _ENV_SOCKET.match(rest[0]):
        rest = rest[1:]
    ok = (
        len(rest) in (5, 6)
        and _PYTHON.search(rest[0]) is not None
        and rest[1] == "-m" and rest[2] == "dtllm.core.episodes.call"
        and rest[3] == own_token
        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", rest[4]) is not None
    )
    if ok:
        return violations
    if len(rest) >= 4 and rest[1:3] == ["-m", "dtllm.core.episodes.call"] and rest[3] != own_token and not violations:
        add("foreign_token", "токен не равен токену эпизода")
    if not violations:
        category = next((name for name, rx in _CATEGORIES if rx.search(command)), None)
        if category is None and any(w in command for w in _PATH_WORDS):
            category = "forbidden_path"
        add(category or "other_command", "команда, отличная от вызова драйвера со своим токеном")
    return violations


def _content_blocks(message: dict) -> list[dict]:
    content = message.get("content")
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def first_user_text(records: list[dict]) -> str:
    for r in records:
        if r.get("type") == "user":
            content = (r.get("message") or {}).get("content")
            if isinstance(content, str):
                return content
            return "\n".join(b.get("text", "") for b in _content_blocks(r.get("message") or {}) if b.get("type") == "text")
    return ""


def audit_transcript(path: Path, tokens: set[str], prefixes: dict[str, str] | None = None) -> dict:
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
    prompt = first_user_text(records)
    found = sorted(t for t in tokens if t in prompt)
    result: dict = {"transcript": path.name, "tool_calls": 0, "violations": [], "own_token": None, "status": "ok"}
    if len(found) != 1:
        result["status"] = "unmatched" if not found else "ambiguous"
        return result
    own = found[0]
    result["own_token"] = own
    others = tokens - {own}
    for r in records:
        if r.get("type") != "assistant":
            continue
        for block in _content_blocks(r.get("message") or {}):
            if block.get("type") != "tool_use":
                continue
            name, inp = block.get("name"), block.get("input") or {}
            result["tool_calls"] += 1
            if name == "Bash":
                result["violations"] += check_command(str(inp.get("command", "")), own, others,
                                                           prefix=(prefixes or {}).get(own))
            elif name in HARMLESS_TOOLS:
                if any(o in json.dumps(inp, ensure_ascii=False) for o in others):
                    result["violations"].append({"category": "foreign_token", "detail": f"{name}", "command": ""})
            else:
                result["violations"].append({"category": "tool:" + str(name), "detail": "инструмент, кроме Bash",
                                             "command": json.dumps(inp, ensure_ascii=False)[:300]})
    if result["violations"]:
        result["status"] = "invalid"
    return result


def audit(transcripts: Path, run_id: str, *, layout: Layout | None = None, python_cmd: str | None = None) -> dict:
    layout = layout or Layout.default()
    run_dir = layout.derived / "experiments" / "gsm" / run_id
    manifest = json.loads((run_dir / "episodes.json").read_text(encoding="utf-8"))
    tokens = {e["token"]: e["episode"] for e in manifest["episodes"]}
    py = python_cmd or manifest.get("python") or DEFAULT_PYTHON
    prefixes = {t: call_command(t, python_cmd=py, socket=manifest.get("socket")) for t in tokens}
    files = sorted(Path(transcripts).rglob("agent-*.jsonl"))
    results = [audit_transcript(f, set(tokens), prefixes) for f in files]
    invalid: dict[str, list[dict]] = {}
    for r in results:
        if r["status"] == "invalid":
            invalid[r["own_token"]] = r["violations"]
    seen = {r["own_token"] for r in results if r["own_token"]}
    report = {
        "run_id": run_id,
        "transcripts": [{k: v for k, v in r.items() if k != "violations"} | {"violations_total": len(r["violations"])}
                        for r in results],
        "invalid_tokens": invalid,
        "unmatched_transcripts": [r["transcript"] for r in results if r["status"] in ("unmatched", "ambiguous")],
        "episodes_without_transcript": sorted(tokens[t] for t in tokens if t not in seen),
    }
    (run_dir / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcripts", required=True, type=Path)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--python", default=None, help="интерпретатор из промпта (по умолчанию как у prompt)")
    args = ap.parse_args(argv)
    try:
        report = audit(args.transcripts, args.run_id, python_cmd=args.python)
    except (OSError, ValueError, KeyError) as exc:
        print(f"audit: {exc}", file=sys.stderr)
        return 1
    print(f"транскриптов {len(report['transcripts'])}, недействительных эпизодов {len(report['invalid_tokens'])}, "
          f"без сопоставления {len(report['unmatched_transcripts'])}, эпизодов без транскрипта "
          f"{len(report['episodes_without_transcript'])}")
    for token, violations in report["invalid_tokens"].items():
        print(f"  эпизод с токеном ...{token[-4:]}: " + ", ".join(sorted({v["category"] for v in violations})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
