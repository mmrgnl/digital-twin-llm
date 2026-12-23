"""Сервер эпизодов по unix-сокету: выдаёт текст задачи, запускает код, принимает одну сдачу.

    .venv/bin/python -m dtllm.tasks.optmodel.server --run-dir DIR --socket PATH

Читает DIR/episodes.json (токен, набор, номер задачи, условие, лимит запусков), пишет DIR/journal.jsonl.
Правильных ответов сервер не знает. После перезапуска счётчики восстанавливаются из журнала.
Операции агента: problem, run (только при лимите больше нуля), submit (один раз, без отзыва о результате).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socketserver
import threading
from datetime import UTC, datetime
from pathlib import Path

from dtllm.core.paths import REPO_ROOT

from .data import questions
from .sandbox import run_code

PARALLEL_RUNS = 4


class Episodes:
    def __init__(self, run_dir: Path) -> None:
        manifest = json.loads((run_dir / "episodes.json").read_text(encoding="utf-8"))
        self.episodes = {e["token"]: e for e in manifest["episodes"]}
        self.text = {d: questions(d) for d in {e["dataset"] for e in manifest["episodes"]}}
        self.journal = run_dir / "journal.jsonl"
        self.runs = dict.fromkeys(self.episodes, 0)
        self.submitted: set[str] = set()
        by_id = {e["episode"]: t for t, e in self.episodes.items()}
        if self.journal.exists():
            for line in filter(str.strip, self.journal.read_text(encoding="utf-8").split("\n")):   # не splitlines: U+2028
                r = json.loads(line)
                if r["op"] == "run":
                    self.runs[by_id[r["episode"]]] += 1
                elif r["op"] == "submit":
                    self.submitted.add(by_id[r["episode"]])
        self.lock = threading.Lock()
        self.slots = threading.Semaphore(PARALLEL_RUNS)

    def _log(self, ep: dict, op: str, **data) -> None:
        rec = {"ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "episode": ep["episode"], "op": op, **data}
        with self.lock, self.journal.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def handle(self, req: dict) -> str:
        ep = self.episodes.get(req.get("token"))
        if ep is None:
            return "ERROR: unknown token"
        token, op, limit = ep["token"], req.get("op"), ep["runs"]
        if op == "problem":
            self._log(ep, "problem")
            return self.text[ep["dataset"]][ep["index"]]
        if op not in ("run", "submit") or (op == "run" and not limit):
            return "ERROR: unknown command"
        code = req.get("code") or ""
        if not code.strip():
            return "ERROR: empty program (pass it on standard input)"
        with self.lock:
            if token in self.submitted:
                return "ERROR: a program was already submitted, the episode is over"
            if op == "run":
                if self.runs[token] >= limit:
                    return "ERROR: no runs left, submit your program"
                self.runs[token] += 1
            else:
                self.submitted.add(token)
            left = limit - self.runs[token]
        try:
            with self.slots:
                res = run_code(code)
            self._log(ep, op, code=code, **res)
        except Exception:                     # сбой сервера, а не программы: попытку возвращаем
            with self.lock:
                if op == "run":
                    self.runs[token] -= 1
                else:
                    self.submitted.discard(token)
            raise
        if op == "submit":
            return "Submitted. The episode is over."
        status = "time limit exceeded" if res["timed_out"] else f"exit code {res['exit_code']}"
        return f"[{status}, {res['seconds']} s, runs left: {left}]\n--- stdout\n{res['stdout']}\n--- stderr\n{res['stderr']}"


def install_client(folder: Path) -> None:
    """Команда агента в нейтральном каталоге: после перезагрузки компьютера /private/tmp пуст."""
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).with_name("client.py"), folder / "client.py")
    wrapper = folder / "om"
    wrapper.write_text(f'#!/bin/sh\nexec {REPO_ROOT}/.venv/bin/python -I {folder}/client.py "$@"\n')
    wrapper.chmod(0o755)


def serve(run_dir: Path, path: Path) -> None:
    episodes = Episodes(run_dir)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            try:
                reply = episodes.handle(json.loads(self.rfile.readline()))
            except Exception as exc:  # noqa: BLE001 - агент должен получить ответ, а сервер жить дальше
                reply = f"ERROR: server failure ({type(exc).__name__})"
            self.wfile.write(reply.encode("utf-8", errors="replace"))

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    install_client(path.parent)
    path.unlink(missing_ok=True)
    with Server(str(path), Handler) as server:
        os.chmod(path, 0o600)
        print(f"optmodel: эпизодов {len(episodes.episodes)}, pid {os.getpid()}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--socket", required=True, type=Path)
    a = ap.parse_args()
    serve(a.run_dir, a.socket)
