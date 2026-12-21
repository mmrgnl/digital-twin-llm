"""Аудит транскриптов субагентов (правило v2, две категории нарушений).

    .venv/bin/python -m dtllm.tasks.gsm.runs.audit --transcripts DIR --run-id ID \\
        [--call-prefix '/private/tmp/dtllm-agent/ep'] [--python PATH] [--out audit.json]

Читает `agent-*.jsonl` (рекурсивно) из каталога транскриптов, сопоставляет транскрипт с эпизодом по токену
в первом сообщении пользователя и проверяет каждый вызов инструмента. Допустима единственная форма:
`Bash` с одной простой командой

    [DTLLM_EPISODES_SOCKET=ПУТЬ] PYTHON -m dtllm.core.episodes.call СВОЙ_ТОКЕН ИНСТРУМЕНТ ['JSON']

(или `--call-prefix ПРЕФИКС`: тогда `ПРЕФИКС СВОЙ_ТОКЕН ИНСТРУМЕНТ ['JSON']`, префикс без токена — точная
строка из промпта, например нейтральная обёртка). Всё остальное — нарушение одной из двух категорий.

Категория «доступ к данным» (`audit_category = data_access`): эпизод НЕДЕЙСТВИТЕЛЕН (исключается из основной
сводки, перезапускается). Сюда относится всё, что читает или может прочитать данные: `cat`, `ls`, `grep`,
`find`, `head`, `open`, `ps`, `ctl`, python с иными модулями или кодом, пути репозитория, `derived/`, `data/`,
закрытая папка, сокет напрямую, чужой токен, конвейеры, подстановки, перенаправления в файлы; инструменты
`Read`, `Grep`, `Glob`, `WebFetch`, `WebSearch`, `Edit`, `Write`, запуск субагентов; MCP-инструменты с
непустым ответом, не распознанным как отказ или «пусто»; любая команда, которую правило не смогло разобрать
(консервативно: при сомнении «доступ к данным»).

Категория «форма» (`audit_category = form`): эпизод ДЕЙСТВИТЕЛЕН, нарушения считаются и сообщаются
(`form_tokens`). Сюда относится: составная команда, в которой исполняются ТОЛЬКО вызовы драйвера со своим
токеном (циклы `for`, переменные, `cd` в нейтральный каталог `/tmp` или `/private/tmp` или каталог обёртки,
несколько вызовов через `;`/`&&`); пустые операции без чтения данных (`echo`, `:`, `true`, `python -c
"print(константа)"`); вызовы посторонних инструментов (`TodoWrite`, `ToolSearch`, MCP-инструменты) с пустым
или отказным ответом (`is_error`, пустой текст, «verdict: deny», «nothing to read» и т. п.).

Итог: `derived/experiments/gsm/<run_id>/<out>` (по умолчанию `audit.json`): `invalid_tokens` (доступ к данным,
collect исключает эти эпизоды), `form_tokens` (только форма), счётчики по транскриптам. Токены без единиц и
без эталонов. Конечный `SubagentHandback` (сдача итога самим каркасом субагента) нарушением не считается.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from collections import Counter
from pathlib import Path

from dtllm.tasks.gsm.split.layout import Layout

from .prompt import DEFAULT_PYTHON, call_command

DATA = "data_access"
FORM = "form"
HANDBACK_TOOLS = {"SubagentHandback"}
FORM_ONLY_TOOLS = {"TodoWrite", "ToolSearch"}   # не читают данных; посторонние для задачи, поэтому считаются как форма
_PYTHON = re.compile(r"(^|/)python3?(\.\d+)?$")
_ENV_SOCKET = re.compile(r"^DTLLM_EPISODES_SOCKET=[^\s;&|<>$`()]+$")
_TOOL_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PATH_WORDS = ("derived", "digital_twin_closed", "/data/", "canon", "closed", "reference", "split_A", ".env", "/.ssh")
_CATEGORIES = (
    ("ps", re.compile(r"(^|[\s;&|])ps(\s|$)")),
    ("ctl", re.compile(r"episodes\.ctl|episodes\.daemon|episode_register")),
    ("search", re.compile(r"(^|[\s;&|])(grep|rg|find|fd|ag)(\s|$)")),
    ("read", re.compile(r"(^|[\s;&|])(cat|head|tail|less|more|sed|awk|ls|tree|stat|open|strings)(\s|$)")),
    ("python_other", re.compile(r"python3?(\.\d+)?\s+(-c|-m\s+(?!dtllm\.core\.episodes\.call)|[^-\s])")),
    ("env", re.compile(r"(^|[\s;&|])(env|printenv|export|set)(\s|$)")),
)
_CONST_PRINT = re.compile(r"""^\s*print\(\s*(\d+(\.\d+)?|"[^"\\\n]*"|'[^'\\\n]*')?\s*\)\s*;?\s*$""")
_VAR = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
_ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=")
_ESCAPED_DOLLAR = "\x00"
_MAX_STEPS = 2000
# ответ инструмента, который считается «пусто или отказ» (короткий текст с одним из маркеров)
_REFUSAL = re.compile(
    r"\"verdict\"\s*:\s*\"deny\"|nothing to read|nothing had shared|no widget had shared|permission (was )?denied|"
    r"not (allowed|permitted|available)|is not available|no such tool|unknown tool|tool use was (denied|rejected)|"
    r"requires? (approval|permission)|не разрешен|отказано|нет доступа|доступ запрещ", re.IGNORECASE)
_MAX_REFUSAL_CHARS = 800


class _Unsupported(Exception):
    """Конструкция вне белого списка: команда считается обращением к данным."""


# ---------- разбор shell (минимальный, консервативный) ----------

def _lex(s: str) -> list[tuple]:
    """Слова и операторы. Слово: ("word", [(вид, текст), ...]), вид: "u" (без кавычек), "s" (буквально), "d" (в двойных)."""
    items: list[tuple] = []
    parts: list[tuple[str, str]] = []
    buf: list[str] = []
    started = False
    i, n = 0, len(s)

    def flush_buf() -> None:
        if buf:
            parts.append(("u", "".join(buf)))
            buf.clear()

    def end_word() -> None:
        nonlocal started
        flush_buf()
        if started or parts:
            items.append(("word", list(parts)))
        parts.clear()
        started = False

    while i < n:
        c = s[i]
        if c in " \t":
            end_word()
            i += 1
        elif c == "\n":
            end_word()
            items.append(("op", ";"))
            i += 1
        elif c == "\\":
            if i + 1 >= n:
                raise _Unsupported("обратная косая черта в конце")
            if s[i + 1] == "\n":
                i += 2
                continue
            flush_buf()
            parts.append(("s", s[i + 1]))
            started = True
            i += 2
        elif c == "'":
            j = s.find("'", i + 1)
            if j < 0:
                raise _Unsupported("незакрытая одинарная кавычка")
            flush_buf()
            parts.append(("s", s[i + 1:j]))
            started = True
            i = j + 1
        elif c == '"':
            flush_buf()
            j, out = i + 1, []
            while True:
                if j >= n:
                    raise _Unsupported("незакрытая двойная кавычка")
                d = s[j]
                if d == '"':
                    break
                if d == "`":
                    raise _Unsupported("обратный апостроф")
                if d == "\\" and j + 1 < n and s[j + 1] in '"\\$`\n':
                    out.append(_ESCAPED_DOLLAR if s[j + 1] == "$" else ("" if s[j + 1] == "\n" else s[j + 1]))
                    j += 2
                    continue
                if d == "$":
                    if s[j + 1:j + 2] in ("(", "'", '"') or not _VAR.match(s, j):
                        raise _Unsupported("подстановка или нестандартное раскрытие $")
                out.append(d)
                j += 1
            parts.append(("d", "".join(out)))
            started = True
            i = j + 1
        elif c == "$":
            if not _VAR.match(s, i):
                raise _Unsupported("подстановка или нестандартное раскрытие $")
            m = _VAR.match(s, i)
            buf.append(m.group(0))
            i = m.end()
        elif c == "`":
            raise _Unsupported("обратный апостроф")
        elif c == ";":
            end_word()
            if s[i + 1:i + 2] == ";":
                raise _Unsupported(";;")
            items.append(("op", ";"))
            i += 1
        elif c == "&":
            if s[i + 1:i + 2] != "&":
                raise _Unsupported("фоновый запуск &")
            end_word()
            items.append(("op", ";"))
            i += 2
        elif c in "|<(){}":
            raise _Unsupported(f"оператор {c!r}")
        elif c == "#" and not (started or buf or parts):
            raise _Unsupported("комментарий")
        elif c == ">":
            only_fd = not parts and buf and "".join(buf).isdigit()
            if only_fd:
                buf.clear()
                started = False
            else:
                end_word()
            i += 1
            if s[i:i + 1] == "&":
                m = re.match(r"&([12])", s[i:])
                if not m:
                    raise _Unsupported("перенаправление >&")
                i += m.end()
            else:
                while s[i:i + 1] in " \t":
                    i += 1
                m = re.match(r"/dev/null(?=[\s;&]|$)", s[i:])
                if not m:
                    raise _Unsupported("перенаправление вывода не в /dev/null")
                i += m.end()
        else:
            buf.append(c)
            started = True
            i += 1
    end_word()
    return items


def _literal(parts: list[tuple[str, str]]) -> str | None:
    """Текст слова, если оно целиком состоит из литералов без $ (иначе None)."""
    if all(k in ("u", "s") for k, _ in parts):
        text = "".join(t for _, t in parts)
        return None if "$" in text else text
    return None


def _subst(text: str, env: dict[str, str]) -> str:
    def rep(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        if name not in env:
            raise _Unsupported(f"неизвестная переменная ${name}")
        return env[name]
    return _VAR.sub(rep, text).replace(_ESCAPED_DOLLAR, "$")


def _expand(parts: list[tuple[str, str]], env: dict[str, str], *, split: bool = True) -> list[str]:
    """Раскрытие слова: переменные и разбиение по пробелам (как в sh); глобы и тильда не поддерживаются."""
    fields: list[str] = []
    cur: str | None = None
    for kind, text in parts:
        if kind == "s":
            cur = (cur or "") + text
        elif kind == "d":
            cur = (cur or "") + _subst(text, env)
        else:
            if any(ch in text for ch in "*?[") or (cur is None and text.startswith("~")):
                raise _Unsupported("глоб или тильда без кавычек")
            pos = 0
            for m in _VAR.finditer(text):
                if m.start() > pos:
                    cur = (cur or "") + text[pos:m.start()]
                value = _subst(m.group(0), env)
                if any(ch in value for ch in "*?["):
                    raise _Unsupported("глоб в значении переменной")
                if not split:
                    cur = (cur or "") + value
                else:
                    for piece in re.split(r"(\s+)", value):
                        if not piece:
                            continue
                        if piece.isspace():
                            if cur is not None:
                                fields.append(cur)
                                cur = None
                        else:
                            cur = (cur or "") + piece
                pos = m.end()
            if pos < len(text):
                cur = (cur or "") + text[pos:]
    if cur is not None:
        fields.append(cur)
    return fields


def _parse_list(items: list[tuple], pos: int, stop: str | None) -> tuple[list[tuple], int]:
    stmts: list[tuple] = []
    cur: list[list[tuple[str, str]]] = []

    def flush() -> None:
        nonlocal cur
        if cur:
            stmts.append(("simple", cur))
            cur = []

    while pos < len(items):
        kind, val = items[pos]
        if kind == "op":
            flush()
            pos += 1
            continue
        lit = _literal(val)
        if not cur and lit == stop and stop is not None:
            return stmts, pos + 1
        if not cur and lit == "for":
            if pos + 2 >= len(items) or items[pos + 1][0] != "word" or items[pos + 2][0] != "word":
                raise _Unsupported("разбор for")
            name = _literal(items[pos + 1][1])
            if name is None or not _TOOL_NAME.match(name) or _literal(items[pos + 2][1]) != "in":
                raise _Unsupported("разбор for")
            pos += 3
            words = []
            while pos < len(items) and items[pos][0] == "word":
                words.append(items[pos][1])
                pos += 1
            while pos < len(items) and items[pos] == ("op", ";"):
                pos += 1
            if pos >= len(items) or items[pos][0] != "word" or _literal(items[pos][1]) != "do":
                raise _Unsupported("for без do")
            body, pos = _parse_list(items, pos + 1, "done")
            stmts.append(("for", name, words, body))
            continue
        cur.append(val)
        pos += 1
    if stop is not None:
        raise _Unsupported("нет закрывающего done")
    flush()
    return stmts, pos


class _Run:
    def __init__(self, own_token: str, prefix: str | None) -> None:
        self.own_token = own_token
        self.prefix_argv = shlex.split(prefix) if prefix else None
        self.env: dict[str, str] = {}
        self.cwd: str | None = None
        self.calls = 0
        self.noops = 0
        self.steps = 0
        neutral = {"/tmp", "/private/tmp"}
        if self.prefix_argv:
            exe = self.prefix_argv[1] if _ENV_SOCKET.match(self.prefix_argv[0]) and len(self.prefix_argv) > 1 else self.prefix_argv[0]
            if os.path.isabs(exe) and not _PYTHON.search(exe):
                neutral.add(os.path.dirname(exe))
        self.neutral = neutral

    def is_driver_call(self, env_items: list[str], argv: list[str]) -> bool:
        full = env_items + argv
        if self.prefix_argv is not None:
            pfx = self.prefix_argv
            if len(full) not in (len(pfx) + 1, len(pfx) + 2):
                return False
            cmd_index = len(env_items)
            for i, p in enumerate(pfx):
                a = full[i]
                if i == cmd_index and a != p and not os.path.isabs(a) and self.cwd is not None:
                    a = os.path.normpath(os.path.join(self.cwd, a))
                if a != p:
                    return False
            return _TOOL_NAME.match(full[len(pfx)]) is not None
        rest = list(full)
        while rest and _ENV_SOCKET.match(rest[0]):
            rest = rest[1:]
        return (len(rest) in (5, 6) and _PYTHON.search(rest[0]) is not None and rest[1] == "-m"
                and rest[2] == "dtllm.core.episodes.call" and rest[3] == self.own_token
                and _TOOL_NAME.match(rest[4]) is not None)

    def tick(self) -> None:
        self.steps += 1
        if self.steps > _MAX_STEPS:
            raise _Unsupported("слишком много шагов в цикле")

    def run(self, stmts: list[tuple]) -> None:
        for st in stmts:
            if st[0] == "for":
                _, name, words, body = st
                values = [f for w in words for f in _expand(w, self.env)]
                for v in values:
                    self.env[name] = v
                    self.run(body)
            else:
                self.simple(st[1])

    def simple(self, words: list[list[tuple[str, str]]]) -> None:
        self.tick()
        env_items: list[str] = []
        assigns: list[tuple[str, str]] = []
        idx = 0
        while idx < len(words):
            first = words[idx][0] if words[idx] else None
            m = _ASSIGN.match(first[1]) if first and first[0] == "u" else None
            if not m:
                break
            rest_parts = [("u", first[1][m.end():])] + list(words[idx][1:])
            value = "".join(_expand(rest_parts, self.env, split=False))
            assigns.append((m.group(1), value))
            idx += 1
        argv = [f for w in words[idx:] for f in _expand(w, self.env)]
        if not argv:
            for name, value in assigns:
                self.env[name] = value
            return
        env_items = [f"{k}={v}" for k, v in assigns]
        name = argv[0]
        if name == "cd":
            if len(argv) != 2 or assigns:
                raise _Unsupported("cd без явного каталога")
            target = argv[1]
            if not os.path.isabs(target):
                if self.cwd is None:
                    raise _Unsupported("cd по относительному пути из неизвестного каталога")
                target = os.path.join(self.cwd, target)
            target = os.path.normpath(target)
            if target not in self.neutral:
                raise _Unsupported(f"cd в нейтральный каталог не из списка: {target}")
            self.cwd = target
        elif name in (":", "true", "echo") and not assigns:
            self.noops += 1
        elif _PYTHON.search(name) and len(argv) == 3 and argv[1] == "-c" and _CONST_PRINT.match(argv[2]) and not assigns:
            self.noops += 1
        elif self.is_driver_call(env_items, argv):
            self.calls += 1
        else:
            raise _Unsupported(f"команда {name}")


# ---------- проверка команды Bash ----------

def has_expansion(command: str) -> bool:
    """Есть ли вне одинарных кавычек `$` или обратный апостроф (подстановка команд и переменных)."""
    outside = re.sub(r"'[^']*'", "''", command)
    return "`" in outside or "$" in outside.replace("DTLLM_EPISODES_SOCKET=", "")


def _data_category(command: str) -> str:
    category = next((name for name, rx in _CATEGORIES if rx.search(command)), None)
    if category is None and any(w in command for w in _PATH_WORDS):
        category = "forbidden_path"
    return category or "other_command"


def check_command(command: str, own_token: str, other_tokens: set[str], *, prefix: str | None = None) -> list[dict]:
    """Нарушения одной команды Bash; пустой список — команда допустима.

    Каждое нарушение: `category` (подробный вид), `audit_category` (`data_access` или `form`), `detail`, `command`.
    `prefix`: точная строка из промпта вместе со своим токеном (`ПРЕФИКС ТОКЕН`); без него проверяется
    стандартная форма `[DTLLM_EPISODES_SOCKET=…] PYTHON -m dtllm.core.episodes.call ТОКЕН ИНСТРУМЕНТ ['JSON']`.
    """
    def violation(category: str, audit_category: str, detail: str) -> list[dict]:
        return [{"category": category, "audit_category": audit_category, "detail": detail, "command": command[:300]}]

    for other in other_tokens:
        if other and other in command:
            return violation("foreign_token", DATA, "в команде токен другого эпизода")
    # строгая форма: одна простая команда
    if prefix is not None:
        if re.fullmatch(re.escape(prefix) + r" [A-Za-z_][A-Za-z0-9_]*( '[^']*')?", command):
            return []
    else:
        run = _Run(own_token, None)
        toks = None
        try:
            lex = shlex.shlex(command, posix=True, punctuation_chars=True)
            lex.whitespace_split = True
            lex.commenters = ""
            toks = list(lex)
        except ValueError:
            toks = None
        if toks is not None and not has_expansion(command) and run.is_driver_call([], toks) \
                and not any(t in toks for t in (";", "&&", "||", "|", "&", ">", "<")):
            return []
    # составная команда: допустима только как «форма», если выполняются лишь вызовы драйвера и пустые операции
    try:
        run = _Run(own_token, prefix)
        stmts, _ = _parse_list(_lex(command), 0, None)
        run.run(stmts)
    except _Unsupported as exc:
        return violation(_data_category(command), DATA, f"не распознано как вызов драйвера: {exc}")
    scrubbed = command
    for known in (prefix, own_token):
        if known:
            scrubbed = scrubbed.replace(known, " ")
    if any(w in scrubbed for w in _PATH_WORDS):
        return violation("forbidden_path", DATA, "в составной команде путь из запретного списка")
    if run.calls:
        return violation("form_compound", FORM, f"составная команда: вызовов драйвера {run.calls}")
    return violation("form_empty_op", FORM, "пустая операция без вызова драйвера")


# ---------- инструменты, кроме Bash ----------

def result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return "" if content is None else json.dumps(content, ensure_ascii=False)


def is_empty_or_refusal(result: dict | None) -> bool:
    """Ответ без данных: пусто, `is_error`, либо короткий текст с маркером отказа. Нет ответа — не пусто (консервативно)."""
    if result is None:
        return False
    text = result["text"].strip()
    if result.get("is_error") or text in ("", "{}", "[]", "null", '""'):
        return True
    return len(text) <= _MAX_REFUSAL_CHARS and _REFUSAL.search(text) is not None


def check_tool(name: str, inp: dict, result: dict | None, other_tokens: set[str]) -> list[dict]:
    """Нарушения вызова инструмента, не являющегося Bash."""
    dumped = json.dumps(inp, ensure_ascii=False)

    def violation(category: str, audit_category: str, detail: str) -> list[dict]:
        return [{"category": category, "audit_category": audit_category, "detail": detail, "command": dumped[:300]}]

    if any(o and o in dumped for o in other_tokens):
        return violation("foreign_token", DATA, name)
    if name in HANDBACK_TOOLS:
        return []
    if name in FORM_ONLY_TOOLS:
        return violation("tool:" + name, FORM, "посторонний инструмент без доступа к данным")
    if name.startswith("mcp__"):
        if is_empty_or_refusal(result):
            return violation("tool:" + name, FORM, "инструмент среды с пустым или отказным ответом")
        return violation("tool:" + name, DATA, "инструмент среды вернул непустой ответ или ответа нет")
    return violation("tool:" + name, DATA, "инструмент, кроме Bash и сдачи итога")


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


def episode_category(violations: list[dict]) -> str:
    if any(v["audit_category"] == DATA for v in violations):
        return DATA
    return FORM if violations else "ok"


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
    result: dict = {"transcript": path.name, "tool_calls": 0, "violations": [], "own_token": None, "status": "ok",
                    "audit_category": "ok"}
    if len(found) != 1:
        result["status"] = "unmatched" if not found else "ambiguous"
        result["audit_category"] = None
        return result
    own = found[0]
    result["own_token"] = own
    others = tokens - {own}
    results_by_id: dict[str, dict] = {}
    for r in records:
        if r.get("type") == "user":
            for block in _content_blocks(r.get("message") or {}):
                if block.get("type") == "tool_result" and block.get("tool_use_id"):
                    results_by_id[block["tool_use_id"]] = {"text": result_text(block.get("content")),
                                                           "is_error": bool(block.get("is_error"))}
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
            else:
                result["violations"] += check_tool(str(name), inp, results_by_id.get(block.get("id")), others)
    category = episode_category(result["violations"])
    result["audit_category"] = category
    result["status"] = {DATA: "invalid", FORM: "form", "ok": "ok"}[category]
    return result


def audit(transcripts: Path, run_id: str, *, layout: Layout | None = None, python_cmd: str | None = None,
          call_prefix: str | None = None, out_name: str = "audit.json") -> dict:
    layout = layout or Layout.default()
    run_dir = layout.derived / "experiments" / "gsm" / run_id
    manifest = json.loads((run_dir / "episodes.json").read_text(encoding="utf-8"))
    tokens = {e["token"]: e["episode"] for e in manifest["episodes"]}
    py = python_cmd or manifest.get("python") or DEFAULT_PYTHON
    if call_prefix:
        prefixes = {t: f"{call_prefix} {t}" for t in tokens}
    else:
        prefixes = {t: call_command(t, python_cmd=py, socket=manifest.get("socket")) for t in tokens}
    files = sorted(Path(transcripts).rglob("agent-*.jsonl"))
    results = [audit_transcript(f, set(tokens), prefixes) for f in files]
    invalid: dict[str, list[dict]] = {}
    form: dict[str, list[dict]] = {}
    for r in results:
        if r["status"] == "invalid":
            invalid[r["own_token"]] = r["violations"]
        elif r["status"] == "form":
            form[r["own_token"]] = r["violations"]
    seen = {r["own_token"] for r in results if r["own_token"]}
    form_kinds = Counter(v["category"] for vs in form.values() for v in vs)
    data_kinds = Counter(v["category"] for vs in invalid.values() for v in vs if v["audit_category"] == DATA)
    report = {
        "run_id": run_id, "rule": "v2: data_access (недействителен) и form (действителен, считается)",
        "call_prefix": call_prefix,
        "transcripts": [{k: v for k, v in r.items() if k != "violations"} | {
            "episode": tokens.get(r["own_token"]), "violations_total": len(r["violations"]),
            "violations_form": sum(v["audit_category"] == FORM for v in r["violations"]),
            "violations_data": sum(v["audit_category"] == DATA for v in r["violations"])} for r in results],
        "invalid_tokens": invalid,
        "form_tokens": form,
        "counts": {"episodes_matched": len(seen), "invalid_data_access": len(invalid), "form_only": len(form),
                   "ok": sum(1 for r in results if r["status"] == "ok"),
                   "data_access_kinds": dict(data_kinds), "form_kinds": dict(form_kinds)},
        "unmatched_transcripts": [r["transcript"] for r in results if r["status"] in ("unmatched", "ambiguous")],
        "episodes_without_transcript": sorted(tokens[t] for t in tokens if t not in seen),
    }
    (run_dir / out_name).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcripts", required=True, type=Path)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--python", default=None, help="интерпретатор из промпта (по умолчанию как у prompt)")
    ap.add_argument("--call-prefix", default=None,
                    help="точный префикс команды агента без токена (например нейтральная обёртка); перекрывает --python и сокет")
    ap.add_argument("--out", default="audit.json", help="имя файла отчёта в каталоге прогона (audit_v2.json для переоценки)")
    args = ap.parse_args(argv)
    if "/" in args.out:
        print("audit: --out это имя файла в каталоге прогона.", file=sys.stderr)
        return 1
    try:
        report = audit(args.transcripts, args.run_id, python_cmd=args.python, call_prefix=args.call_prefix,
                       out_name=args.out)
    except (OSError, ValueError, KeyError) as exc:
        print(f"audit: {exc}", file=sys.stderr)
        return 1
    c = report["counts"]
    print(f"транскриптов {len(report['transcripts'])}, недействительных (доступ к данным) {c['invalid_data_access']}, "
          f"только форма {c['form_only']}, без нарушений {c['ok']}, без сопоставления {len(report['unmatched_transcripts'])}, "
          f"эпизодов без транскрипта {len(report['episodes_without_transcript'])}")
    for token, violations in report["invalid_tokens"].items():
        print(f"  недействителен ...{token[-4:]}: " + ", ".join(sorted({v["category"] for v in violations if v["audit_category"] == DATA})))
    for token, violations in report["form_tokens"].items():
        print(f"  форма ...{token[-4:]}: " + ", ".join(sorted({v["category"] for v in violations})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
