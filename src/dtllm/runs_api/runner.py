"""Исполнение эпизодов подготовленного прогона: транскрипты в формате Claude Code, состояние, продолжение.

Транскрипт `agent-<эпизод>-<попытка>.jsonl` читают `runs.audit` и `runs.episode_stats` семейства без изменений.
Правило повторов (предрегистрации): эпизод, в котором были вызовы сервера, не повторяется; эпизод без вызовов при
сбое API, демона или самого исполнителя повторяется, всего до трёх попыток. Сбой одного эпизода прогон не прерывает. Отказ модели (ответила и ничего не вызвала) не повторяется.
Транскрипт неудачной попытки без вызовов переименовывается в `failed-*` (аудит его не читает).
"""

from __future__ import annotations

import datetime
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from dtllm.core.episodes.daemon import _short_id
from dtllm.core.episodes.protocol import request, socket_path

from .families import CALL_PREFIX, COMPACT, Run, RunsApiError, build_prompt, template_sha256
from .providers import TOOL_NAME, ApiError, ConfigError
from .shell import DaemonDown, Shell

STATE_NAME = "runs_api_state.json"
MAX_ATTEMPTS = 3
DEFAULT_MAX_TURNS = 500        # у прежних агентов жёсткого предела не было, наибольшее наблюдавшееся около 410
RETRIABLE = ("running", "api_error", "infra_error", "config_error")
LABEL_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-.")


def check_label(label: str) -> str:
    """Метка модели в плане: `analysis_report` A разбирает имя метода по «_», поэтому подчёркивания нельзя."""
    if not label or not set(label) <= LABEL_CHARS:
        raise RunsApiError(f"метка модели {label!r}: латиница, цифры, дефис и точка (без «_» и пробелов)")
    return label


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Transcript:
    """Дописываемый JSONL; секрет на всякий случай вырезается из каждой строки."""

    def __init__(self, path: Path, secrets: tuple[str, ...]) -> None:
        self.path = path
        self.secrets = secrets
        path.write_text("", encoding="utf-8")
        path.chmod(0o600)

    def add(self, kind: str, message: dict) -> None:
        record = {"type": kind, "uuid": str(uuid.uuid4()), "timestamp": _now(),
                  "message": {"role": kind, **message}}
        line = _utf8(scrub(json.dumps(record, ensure_ascii=False), self.secrets))
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _utf8(text: str) -> str:
    """Одиночные суррогаты заменяются: иначе не записать транскрипт (и отчёт аудита по нему)."""
    return text.encode("utf-8", "replace").decode("utf-8")


def scrub(text: str, secrets: tuple[str, ...]) -> str:
    for s in secrets:
        if len(s) >= 6:
            text = text.replace(s, "***")
    return text


class State:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"models": {}, "episodes": {}}

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(_utf8(json.dumps(self.data, ensure_ascii=False, indent=1)) + "\n", encoding="utf-8")
        tmp.chmod(0o600)
        tmp.replace(self.path)

    def set(self, episode: str, **values) -> None:
        with self.lock:
            self.data["episodes"].setdefault(episode, {}).update(values)
            self.save()


@dataclass
class Options:
    agent_model: str
    model_info: dict                              # model, provider, base_url, ... (без ключа): сверяется при --resume
    chat_factory: Callable[[], object]
    parallel: int = 4
    max_turns: int = DEFAULT_MAX_TURNS
    episodes: tuple[str, ...] = ()
    resume: bool = False
    call_prefix: str | None = None
    secrets: tuple[str, ...] = field(default=(), repr=False)
    log: Callable[[str], None] = print


def run_episode(prompt: str, chat, shell: Shell, transcript: Transcript, max_turns: int) -> dict:
    """Цикл одного эпизода. Возвращает status (done | max_turns), turns, stop, model."""
    chat.start(prompt)
    transcript.add("user", {"content": prompt})
    model = stop = ""
    for turns in range(1, max_turns + 1):
        turn = chat.step()
        model, stop = turn.model, turn.stop
        content = [{"type": "text", "text": turn.text}] if turn.text else []
        names = []
        for call in turn.tool_calls:
            # «Bash» в транскрипте означает инструмент shell; чужие имена сохраняются, их отмечает аудит
            name = "Bash" if call.name == TOOL_NAME else (f"unknown:{call.name}" if call.name == "Bash" else call.name)
            names.append(name)
            content.append({"type": "tool_use", "id": call.id, "name": name, "input": call.input})
        transcript.add("assistant", {"id": turn.message_id or "msg_" + uuid.uuid4().hex, "model": turn.model,
                                     "content": content, "usage": turn.usage, "stop_reason": turn.stop})
        if not turn.tool_calls:
            return {"status": "done", "turns": turns, "stop": stop, "model": model}
        results = []
        for call, name in zip(turn.tool_calls, names):
            if name != "Bash":
                text, is_error = f"Нет такого инструмента: {call.name}. Доступен только {TOOL_NAME}.", True
            elif not isinstance(call.input.get("command"), str):
                text, is_error = f"Инструмент {TOOL_NAME} принимает аргумент command (строка).", True
            else:
                text, is_error = shell.run(call.input["command"])
            results.append((call.id, text, is_error))
            transcript.add("user", {"content": [{"type": "tool_result", "tool_use_id": call.id, "content": text,
                                                 "is_error": is_error}]})
        chat.add_results(results)
    return {"status": "max_turns", "turns": max_turns, "stop": stop, "model": model}


class Daemon:
    def __init__(self, socket: str) -> None:
        self.socket = socket

    def calls(self) -> dict[str, int]:
        """Короткий id сессии -> число вызовов сервера (эпизод при этом не запускается)."""
        try:
            resp = request(self.socket, {"op": "status"}, timeout=60)
        except OSError as exc:
            raise RunsApiError(f"демон эпизодов не отвечает на {self.socket}: {exc}. Если он остановлен, токены "
                               "прогона потеряны: подготовьте новый прогон (runs.prepare).") from None
        return {s["id"]: s["calls"] for s in resp["sessions"]}


def _set_aside(path: Path) -> None:
    """Транскрипт попытки без вызовов: переименовать в `failed-*`, аудит его не читает."""
    if path.exists():
        path.replace(path.with_name(f"failed-{path.name}"))


def _run_one(run: Run, ep: dict, opts: Options, state: State, daemon: Daemon, stop: threading.Event) -> str:
    name, sid = ep["episode"], _short_id(ep["token"])
    prefix = opts.call_prefix or CALL_PREFIX[run.family]
    while not stop.is_set():
        attempt = state.data["episodes"].get(name, {}).get("attempts", 0) + 1
        state.set(name, attempts=attempt, status="running", agent_model=opts.agent_model, started=_now())
        path = run.transcripts / f"agent-{name}-{attempt}.jsonl"
        shell = Shell(ep["token"], prefix, daemon.socket, compact=COMPACT[run.family])
        prompt = build_prompt(run, ep, prefix)          # ошибка подготовки касается всего прогона
        try:
            result = run_episode(prompt, opts.chat_factory(), shell,
                                 Transcript(path, opts.secrets), opts.max_turns)
        except ConfigError as exc:
            stop.set()
            state.set(name, attempts=attempt - 1, status="config_error", error=scrub(str(exc), opts.secrets)[:500])
            if not daemon.calls().get(sid):
                _set_aside(path)
            raise
        except Exception as exc:                        # любой сбой касается только этого эпизода
            status = "api_error" if isinstance(exc, ApiError) else "infra_error"
            error = scrub(f"{type(exc).__name__}: {exc}", opts.secrets)[:500]
            calls = 0 if isinstance(exc, DaemonDown) and not path.exists() else daemon.calls().get(sid, 0)
            state.set(name, status=status, error=error, calls=calls)
            if calls:
                opts.log(f"{name}: {status}, вызовы уже были, эпизод не повторяется: {error}")
                return status
            _set_aside(path)
            opts.log(f"{name}: {status} без вызовов, попытка {attempt} из {MAX_ATTEMPTS}: {error}")
            if attempt >= MAX_ATTEMPTS or isinstance(exc, DaemonDown):
                return status
            continue
        calls = daemon.calls().get(sid, 0)
        state.set(name, calls=calls, finished=_now(), error=None, **result)
        opts.log(f"{name}: {result['status']}, ходов {result['turns']}, вызовов сервера {calls}")
        return result["status"]
    return "skipped"


def select_episodes(run: Run, opts: Options) -> list[dict]:
    known = {e["episode"] for e in run.manifest["episodes"]}
    if set(opts.episodes) - known:
        raise RunsApiError(f"нет эпизодов {sorted(set(opts.episodes) - known)}")
    out = [e for e in run.manifest["episodes"] if e["agent_model"] == opts.agent_model
           and (not opts.episodes or e["episode"] in opts.episodes)]
    if not out:
        labels = sorted({e["agent_model"] for e in run.manifest["episodes"]})
        raise RunsApiError(f"в прогоне нет эпизодов с меткой {opts.agent_model!r}; в манифесте: {labels}")
    return out


def execute(run: Run, opts: Options) -> dict[str, int]:
    """Прогнать эпизоды метки `opts.agent_model`; вернуть число эпизодов по статусам."""
    check_label(opts.agent_model)
    template = run.manifest.get("prompt_template")
    if template_sha256(run.family, template) != run.manifest.get("prompt_sha256"):
        raise RunsApiError(f"шаблон промпта {template} изменён после prepare (sha256 не совпадает)")
    episodes = select_episodes(run, opts)
    daemon = Daemon(socket_path(run.manifest.get("socket")))
    calls = daemon.calls()
    lost = sum(_short_id(e["token"]) not in calls for e in episodes)
    if lost:
        raise RunsApiError(f"демон не знает {lost} токенов прогона (перезапускался?): подготовьте новый прогон.")
    run.transcripts.mkdir(mode=0o700, exist_ok=True)
    state = State(run.transcripts / STATE_NAME)
    info = {"model": opts.model_info, "max_turns": opts.max_turns}
    before = state.data["models"].get(opts.agent_model)
    # настройки закрепляются за меткой, только когда по ней что-то сыграно: до этого id и адрес можно исправить
    played = any(calls.get(_short_id(e["token"]))
                 or state.data["episodes"].get(e["episode"], {}).get("status") in ("done", "max_turns")
                 for e in run.manifest["episodes"] if e["agent_model"] == opts.agent_model)
    if before and before != info and played:
        raise RunsApiError(f"метка {opts.agent_model} уже прогонялась с другими настройками {before}; не смешивайте.")
    if not opts.resume and any(e["episode"] in state.data["episodes"] for e in episodes):
        raise RunsApiError("часть этих эпизодов уже запускалась: для продолжения добавьте --resume")
    state.data["models"][opts.agent_model] = info
    state.data["prompt_sha256"] = run.manifest.get("prompt_sha256")
    state.save()
    todo, counts = [], {}
    for ep in episodes:
        rec = state.data["episodes"].get(ep["episode"])
        made = calls.get(_short_id(ep["token"]), 0)
        if made or (rec and (rec["status"] not in RETRIABLE or rec.get("attempts", 0) >= MAX_ATTEMPTS)):
            counts["skipped"] = counts.get("skipped", 0) + 1
        else:
            todo.append(ep)
            for leftover in run.transcripts.glob(f"agent-{ep['episode']}-*.jsonl"):
                _set_aside(leftover)                    # прерванная попытка без вызовов (процесс был убит)
    opts.log(f"эпизодов к запуску: {len(todo)}, пропущено (уже сыграны): {counts.get('skipped', 0)}")
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=max(1, opts.parallel)) as pool:
        futures = [pool.submit(_run_one, run, ep, opts, state, daemon, stop) for ep in todo]
        try:
            for f in as_completed(futures):
                status = f.result()
                counts[status] = counts.get(status, 0) + 1
        except BaseException:
            stop.set()
            for f in futures:
                f.cancel()
            raise
    return counts
