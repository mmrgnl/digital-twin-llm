"""Проверка установки: Python, пакеты, данные, sha256 манифестов и пробный эпизод на подставной модели.

    python -m dtllm.runs_api.check              # всё, включая закрытые данные
    python -m dtllm.runs_api.check --open-only  # без закрытых папок (до получения closed.tar.gz)
    python -m dtllm.runs_api.check --no-trial   # без пробных эпизодов

Печатает только имена файлов и числа несовпадений: значения эталонов не выводятся. Сеть и ключи не нужны.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml

from dtllm.core.paths import REPO_ROOT, closed_dir

from .pack import RAW_FILES

PACKAGES = ("anthropic", "highspy", "jsonschema", "mcp", "networkx", "numpy", "openpyxl", "ortools", "pandas",
            "yaml", "scipy", "xlrd")
# sha256 замороженных настроек простых методов (предрегистрации B и C; A: тот же файл, что в прогонах A)
TUNED = {
    "experiments/gsm/baselines_tune/2026-12-21_k30/selected.json":
        "b7c5853877951b30972c3cf6ecb3faa66d33da6536fea4616ab933314df497a9",
    "experiments/salbp/baselines_tune/2026-12-21_k30/selected.json":
        "dcb6e217e2286bd26ec9de904b2603daeaae25c1386491812fd69a0c902f4207",
    "experiments/ihtc/baselines_tune/2026-12-22_k30/selected.json":
        "b801745c2e72be227f9f045c104e818d5551d7cd4e6314b282505608a9fc9f93",
}
SHOW = 3   # сколько проблемных файлов называть


@dataclass
class Roots:
    repo: Path
    derived: Path
    closed_a: Path
    closed_b: Path
    closed_c: Path

    @classmethod
    def default(cls) -> "Roots":
        from dtllm.tasks.ihtc.paths import closed_dir_c
        from dtllm.tasks.salbp.paths import closed_dir_b
        return cls(REPO_ROOT, REPO_ROOT / "derived", closed_dir(), closed_dir_b(), closed_dir_c())


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []

    def add(self, name: str, problems: list[str]) -> None:
        if not problems:
            print(f"  ок      {name}")
            return
        text = "; ".join(problems[:SHOW]) + (f"; и ещё {len(problems) - SHOW}" if len(problems) > SHOW else "")
        print(f"  ОШИБКА  {name}: {text}")
        self.errors.append(f"{name}: {text}")


def file_problem(path: Path, expected: str | None = None) -> str | None:
    if not path.is_file():
        return f"нет {path.name} ({path.parent})"
    if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        return f"испорчен {path.name} (sha256 не совпадает)"
    if expected is None and path.suffix == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return f"испорчен {path.name} (не JSON)"
    return None


def _problems(items) -> list[str]:
    return [p for p in items if p]


def check_environment(report: Report) -> None:
    report.add(f"Python {sys.version.split()[0]} (нужен 3.12 или новее)",
               [] if sys.version_info >= (3, 12) else ["слишком старый"])
    missing = []
    for name in PACKAGES:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    report.add("пакеты", [f"не установлены: {', '.join(missing)} (uv sync)"] if missing else [])


def _split(roots: Roots, family: str, name: str) -> dict:
    return yaml.safe_load((roots.repo / "experiments" / family / name).read_text(encoding="utf-8"))


def check_open(report: Report, roots: Roots) -> None:
    d = roots.derived
    report.add("A: исходные таблицы Willems (data/)", _problems(file_problem(roots.repo / rel) for rel in RAW_FILES))
    split_a = _split(roots, "gsm", "split_A.yaml")
    copies = [(part, c["copy_id"]) for part, by in split_a["copies_public"].items() for cs in by.values() for c in cs]
    report.add("A: открытые копии и эталоны", _problems(
        [file_problem(d / "canon" / "A_perturbed" / f"{cid}.yaml") for _, cid in copies]
        + [file_problem(d / "reference" / "A" / "exact_perturbed" / m / f"{cid}.json")
           for _, cid in copies for m in ("moncayo", "corrected")]))
    chains = [f"{c}" for cs in split_a["parts"].values() for c in cs]
    report.add("A: эталоны оригиналов", _problems(
        [file_problem(d / "reference" / "A" / "exact" / "corrected" / f"chain_{c}.json") for c in chains]
        + [file_problem(d / "reference" / "A" / "moncayo" / "35min" / f"chain_{c}.json") for c in chains]))
    split_b = _split(roots, "salbp", "split_B.yaml")
    ids = [c["copy_id"] for by in split_b["copies_public"].values() for cs in by.values() for c in cs]
    report.add("B: открытые копии и эталоны", _problems(
        [file_problem(d / "canon" / "B_perturbed" / f"{i}.yaml") for i in ids]
        + [file_problem(d / "reference" / "B" / "exact_perturbed" / f"{i}.json") for i in ids]
        + [file_problem(d / "reference" / "B" / n) for n in ("exact_summary.csv", "perturbed_summary.csv")]))
    split_c = _split(roots, "ihtc", "split_C.yaml")
    units = {u: v for u, v in split_c["units"].items() if v["part"] != "test"}
    report.add("C: открытые задачи и эталоны", _problems(
        [file_problem(d / "canon" / "C_split" / f"{u}.yaml", v["sha256"]) for u, v in units.items()]
        + [file_problem(d / "reference" / "C" / "split" / f"{u}.json") for u in units]))
    report.add("настройки простых методов", _problems(file_problem(d / rel, sha) for rel, sha in TUNED.items()))


def _manifest(report: Report, name: str, path: Path, expected: str) -> dict | None:
    problem = file_problem(path, expected)
    report.add(f"{name}: манифест совпадает с split_*.yaml", _problems([problem]))
    return None if problem else json.loads(path.read_text(encoding="utf-8"))


def check_closed(report: Report, roots: Roots) -> None:
    for name, split_name, base in (("A", "split_A.yaml", roots.closed_a), ("A-v2", "split_A_v2.yaml", roots.closed_a / "v2")):
        manifest = _manifest(report, name, base / "manifest.json",
                             _split(roots, "gsm", split_name)["manifest_sha256"])
        if manifest:
            test = {c: m for c, m in manifest["copies"].items() if m["part"] == "test"}
            report.add(f"{name}: копии test ({len(test)}) и эталоны", _problems(
                [file_problem(base / "canon" / f"{c}.yaml", m["sha256"]) for c, m in test.items()]
                + [file_problem(base / "reference" / model / f"{c}.json")
                   for c in test for model in ("moncayo", "corrected")]))
    base = roots.closed_b
    manifest = _manifest(report, "B", base / "manifest.json", _split(roots, "salbp", "split_B.yaml")["manifest_sha256"])
    if manifest:
        test = {c: m for c, m in manifest["copies"].items() if m["part"] == "test"}
        report.add(f"B: копии test ({len(test)}) и эталоны", _problems(
            [file_problem(base / "canon" / f"{c}.yaml", m["sha256"]) for c, m in test.items()]
            + [file_problem(base / "reference" / f"{c}.json") for c in test]
            + [file_problem(base / "test_summary.csv"), file_problem(base / "originals_ref" / "exact_summary.csv")]))
        originals = list((base / "originals_ref" / "exact").rglob("*.json"))
        units = [u for u, m in manifest["units"].items() if m["part"] == "test"]
        have = {p.stem for p in originals}
        report.add(f"B: эталоны оригиналов test ({len(units)})",
                   [f"нет эталонов: {len(set(units) - have)}"] if set(units) - have else
                   _problems(file_problem(p) for p in originals))
    base = roots.closed_c
    manifest = _manifest(report, "C", base / "manifest.json", _split(roots, "ihtc", "split_C.yaml")["manifest_sha256"])
    if manifest:
        units = manifest["units"]
        report.add(f"C: задачи test ({len(units)}) и эталоны", _problems(
            [file_problem(base / "canon" / f"{u}.yaml", v["canon_sha256"]) for u, v in units.items()]
            + [file_problem(base / "reference" / f"{u}.json", v["reference_sha256"]) for u, v in units.items()]))


def trial(family: str, canon: Path, workdir: Path, socket: str) -> list[str]:
    """Один эпизод на подставной модели: демон, сервер задачи, команда агента, аудит транскрипта."""
    from dtllm.core.episodes.ctl import register
    from dtllm.tasks.gsm.runs.audit import audit_transcript

    from .families import CALL_PREFIX, COMPACT
    from .providers import ScriptedChat
    from .runner import Transcript, run_episode
    from .shell import Shell

    log = workdir / f"{family}.jsonl"
    if family == "gsm":
        from dtllm.tasks.gsm.mcp_command import server_argv
        argv = server_argv(canon, budget=5, log=log)
    elif family == "salbp":
        from dtllm.tasks.salbp.mcp_command import server_argv
        argv = server_argv(canon, budget=5, log=log)
    else:
        from dtllm.tasks.ihtc.mcp_command import server_argv
        argv = server_argv(canon, budget=5, log=log)
    token = register(socket, argv, lazy=True)
    command = f"{CALL_PREFIX[family]} {token}"
    chat = ScriptedChat([f"{command} tools",
                         f"{command} {'get_problem' if family == 'ihtc' else 'get_summary'} '{{}}'"])
    path = workdir / f"agent-{family}.jsonl"
    run_episode(f"пробный эпизод {token}", chat, Shell(token, CALL_PREFIX[family], socket, compact=COMPACT[family]),
                Transcript(path, ()), max_turns=5)
    problems = [f"ошибка инструмента: {text[:200]}" for _, text, err in chat.results if err]
    result = audit_transcript(path, {token}, {token: command}, "v3")
    if result["status"] != "ok":
        problems.append(f"аудит: {result['status']}")
    return problems


def check_trial(report: Report, roots: Roots) -> None:
    from dtllm.tasks.gsm.runs.prepare import ensure_daemon
    from dtllm.core.episodes.protocol import request

    split_c = _split(roots, "ihtc", "split_C.yaml")
    unit = sorted(u for u, v in split_c["units"].items() if v["part"] == "tune")[0]
    tune_b = sorted(_split(roots, "salbp", "split_B.yaml")["units"].items())
    graph = next(u for u, m in tune_b if m["part"] == "tune")
    found_b = sorted((roots.repo / "canon" / "B").rglob(f"{graph}.yaml"))
    canons = {"gsm": roots.repo / "canon" / "A" / "chain_01.yaml",
              "salbp": found_b[0] if found_b else roots.repo / "canon" / "B" / f"{graph}.yaml",
              "ihtc": roots.derived / "canon" / "C_split" / f"{unit}.yaml"}
    work = Path(tempfile.mkdtemp(prefix="dtllm-check-", dir="/tmp"))   # короткий путь: предел длины unix-сокета
    socket = str(work / "s.sock")
    try:
        ensure_daemon(socket, work / "daemon.log")
        for family, canon in canons.items():
            try:
                problems = trial(family, canon, work, socket) if canon.is_file() else [f"нет {canon}"]
            except Exception as exc:  # noqa: BLE001 - любая поломка установки должна попасть в отчёт
                problems = [f"{type(exc).__name__}: {exc}"]
            report.add(f"пробный эпизод {family} на подставной модели", problems)
        request(socket, {"op": "shutdown"}, timeout=60)
    except (OSError, RuntimeError) as exc:
        report.add("пробные эпизоды", [f"демон эпизодов: {exc}"])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_check(roots: Roots, *, open_only: bool = False, no_trial: bool = False) -> list[str]:
    report = Report()
    check_environment(report)
    for name, step in (("открытые данные", lambda: check_open(report, roots)),
                       ("закрытые данные", None if open_only else lambda: check_closed(report, roots)),
                       ("пробные эпизоды", None if no_trial else lambda: check_trial(report, roots))):
        if step is None:
            continue
        print(f"{name}:")
        try:
            step()
        except (OSError, ValueError, KeyError, StopIteration, IndexError) as exc:
            report.add(name, [f"{type(exc).__name__}: {exc}"])
    return report.errors


def main(argv: list[str] | None = None, *, roots: Roots | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--open-only", action="store_true")
    ap.add_argument("--no-trial", action="store_true")
    args = ap.parse_args(argv)
    errors = run_check(roots or Roots.default(), open_only=args.open_only, no_trial=args.no_trial)
    print(f"\nОшибок: {len(errors)}" if errors else "\nВсё в порядке.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
