"""Песочница, сервер, проверка ответов и разбор команд. Наборы данных для тестов не нужны (кроме помеченных)."""

import json
import sys

import pytest

from dtllm.core.paths import REPO_ROOT
from dtllm.tasks.optmodel import analysis, runs, server
from dtllm.tasks.optmodel.data import DATA_DIR, FILES, TOLERANCES, correct, parse_number, questions
from dtllm.tasks.optmodel.sandbox import run_code

mac = pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec есть только в macOS")


@mac
def test_solvers_work_inside_sandbox():
    code = """
from ortools.linear_solver import pywraplp
from ortools.sat.python import cp_model
import highspy, numpy, pandas, networkx
from scipy.optimize import linprog
s = pywraplp.Solver.CreateSolver("SCIP")
x = s.IntVar(0, 10, "x"); s.Add(2 * x <= 7); s.Maximize(x); s.Solve()
r = linprog([-1], A_ub=[[2]], b_ub=[7], method="highs")
print("LP", r.fun)
print("OBJECTIVE:", s.Objective().Value())
"""
    res = run_code(code)
    assert res["exit_code"] == 0, res["stderr"]
    assert float(res["objective"]) == 3


@mac
@pytest.mark.parametrize("code", [
    f"print(open({str(REPO_ROOT / 'README.md')!r}).read()[:50])",
    f"import os; print(os.listdir({str(REPO_ROOT / 'data')!r}))",
    "import dtllm; print(dtllm.__file__)",
    "import os; print(os.listdir('/private/tmp'))",
    "import socket; socket.create_connection(('1.1.1.1', 80), 3); print('net')",
    "import os; print(open(os.path.expanduser('~pisarikmaksim/.zshrc')).read()[:10])",
    "open('/private/tmp/om_escape', 'w').write('x'); print('written')",
])
def test_sandbox_blocks(code):
    res = run_code(code)
    assert res["exit_code"] != 0 and res["stdout"] == ""


@mac
def test_time_limit():
    res = run_code("while True: pass", time_limit=1)
    assert res["timed_out"] and res["seconds"] < 5


def test_answer_check():
    assert correct(100.00001, 100.0) and not correct(100.001, 100.0) and correct(100.001, 100.0, 1e-4)
    assert correct(0.0, 0.0) and not correct(None, 5.0) and correct(None, None)
    assert parse_number("1,250.5") == 1250.5 and parse_number("No Best Solution") is None


@mac
def test_server_limits(tmp_path, monkeypatch):
    eps = [{"episode": "a", "token": "ta", "dataset": "d", "index": 0, "condition": "solver", "runs": 1},
           {"episode": "b", "token": "tb", "dataset": "d", "index": 0, "condition": "single", "runs": 0}]
    (tmp_path / "episodes.json").write_text(json.dumps({"episodes": eps}))
    monkeypatch.setattr(server, "questions", lambda d: ["TEXT"])
    s = server.Episodes(tmp_path)
    assert s.handle({"token": "ta", "op": "problem"}) == "TEXT"
    assert s.handle({"token": "zz", "op": "problem"}).startswith("ERROR")
    assert "7" in s.handle({"token": "ta", "op": "run", "code": "print(7)"})
    assert "no runs left" in s.handle({"token": "ta", "op": "run", "code": "print(7)"})
    assert "unknown command" in s.handle({"token": "tb", "op": "run", "code": "print(7)"})
    assert s.handle({"token": "tb", "op": "submit", "code": "print('OBJECTIVE: 7')"}) == "Submitted. The episode is over."
    again = server.Episodes(tmp_path)              # счётчики восстанавливаются из журнала
    assert "already submitted" in again.handle({"token": "tb", "op": "submit", "code": "print(1)"})
    assert "no runs left" in again.handle({"token": "ta", "op": "run", "code": "print(7)"})


@mac
def test_server_survives_odd_text(tmp_path, monkeypatch):
    eps = [{"episode": "a", "token": "ta", "dataset": "d", "index": 0, "condition": "solver", "runs": 2}]
    (tmp_path / "episodes.json").write_text(json.dumps({"episodes": eps}))
    monkeypatch.setattr(server, "questions", lambda d: ["TEXT"])
    s = server.Episodes(tmp_path)
    s.handle({"token": "ta", "op": "run", "code": "print('a\u2028b')"})
    with pytest.raises(UnicodeEncodeError):
        s.handle({"token": "ta", "op": "submit", "code": "print('\ud800')"})
    again = server.Episodes(tmp_path)
    assert again.runs["ta"] == 1 and not s.submitted
    assert s.handle({"token": "ta", "op": "submit", "code": "print(1)"}).startswith("Submitted")


def test_audit_broken_transcript(fake_run, tmp_path):
    _, eps, _ = fake_run
    tr = tmp_path / "t"
    tr.mkdir()
    _transcript(tr / "agent-0.jsonl", eps[0]["token"], f"{runs.CALL} {eps[0]['token']} problem")
    with (tr / "agent-0.jsonl").open("a") as f:
        f.write('{"type": "assis')
    (tr / "agent-1.jsonl").write_text("")
    a = runs.audit("r", tr)
    assert [x["kind"] for x in a["episodes"][eps[0]["episode"]]["flags"]] == ["broken"] and a["unmatched"] == ["agent-1.jsonl"]


def test_command_form():
    c = f"{runs.CALL} tok"
    assert runs.check_command(f"{c} problem", "tok") is None
    assert runs.check_command(f"{c} run <<'PY'\nprint(1)\nPY", "tok") is None
    for bad in (f"{c} run <<PY\n$(cat x)\nPY", f"{c} problem; ls", f"{c} run <<'PY'\nprint(1)\nPY\ncat x\nPY", "cat /etc/hosts", f"{runs.CALL} other problem",
                f"{c} problem | head"):
        assert runs.check_command(bad, "tok") == "data"


def test_prompts():
    solver, single = runs.render_prompt("tok", "solver"), runs.render_prompt("tok", "single")
    assert "{" not in solver.replace("{call}", "x") and "tok run" in solver and "8 runs" in solver
    assert "tok run" not in single and "tok submit" in single and "{" not in single


def test_test_sets_need_frozen_flag():
    with pytest.raises(ValueError, match="закрытый тест"):
        runs.prepare("x", ["mamo_complex", "optmath"], None, 1, 1, False)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="наборы не скачаны")
@pytest.mark.parametrize("name", FILES)
def test_dataset_snapshot(name):
    assert len(questions(name)) == FILES[name][2]


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    """Прогон на выдуманных наборах: 3 + 2 задачи, 2 порции."""
    monkeypatch.setattr(runs, "run_dir", lambda run_id: tmp_path / run_id)
    monkeypatch.setattr(runs, "FILES", {"optmath": ("", "", 3), "industryor": ("", "", 2)})
    monkeypatch.setattr(runs, "answers", lambda name: [1.0] * 3)
    paths = runs.prepare("r", ["optmath", "industryor"], None, 1, 2, True)
    return tmp_path / "r", json.loads((tmp_path / "r" / "episodes.json").read_text())["episodes"], paths


def _transcript(path, token, command, ts="2026-01-01T00:00:00Z", model=None):
    msg = {"id": "m1", "model": model or runs.MODEL, "usage": {"output_tokens": 5},
           "content": [{"type": "tool_use", "name": "Bash", "input": {"command": command}}]}
    path.write_text(json.dumps({"type": "user", "message": {"content": f"{runs.CALL} {token} problem"}}) + "\n"
                    + json.dumps({"type": "assistant", "timestamp": ts, "message": msg}) + "\n")


def test_prepare_slices_and_rerun(fake_run):
    d, eps, paths = fake_run
    assert len(eps) == 10 and len(paths) == 2
    for k, p in enumerate(paths):
        assert all((e["token"] in p.read_text()) == (e["slice"] == k) for e in eps)
    first = [e for e in eps if e["slice"] == 0]
    (d / "journal.jsonl").write_text("".join(json.dumps({"episode": e["episode"], "op": "problem"}) + "\n" for e in first[:-1]))
    text = runs.rerun("r", 0).read_text()
    assert first[-1]["token"] in text and first[0]["token"] not in text
    assert runs.progress("r")[0] == {"total": 5, "started": 4, "submitted": 0}


def test_report_guard_and_audit(fake_run, tmp_path):
    d, eps, _ = fake_run
    tr = tmp_path / "t"
    tr.mkdir()
    log = [{"episode": e["episode"], "op": "submit", "objective": "1.0", "exit_code": int(k == 2), "timed_out": k == 3}
           for k, e in enumerate(eps)]
    (d / "journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log[:-1]))
    for k, e in enumerate(eps):
        _transcript(tr / f"agent-{k}.jsonl", e["token"], f"cat x  # {runs.CALL} {eps[5]['token']}" if k == 0 else f"{runs.CALL} {e['token']} problem")
    _transcript(tr / "agent-again.jsonl", eps[1]["token"], f"{runs.CALL} {eps[1]['token']} problem", "2026-01-02T00:00:00Z")
    with pytest.raises(ValueError, match="сначала audit"):
        runs.report("r")
    a = runs.audit("r", tr)
    assert len(a["episodes"]) == 10 and not a["missing"] and a["episodes"][eps[1]["episode"]]["output_tokens"] == 10
    with pytest.raises(ValueError, match="не закрыто 1, отклонений без решения 1"):
        runs.report("r")
    (d / "closed.json").write_text(json.dumps({eps[-1]["episode"]: "обрыв"}))
    (d / "audit_decisions.json").write_text(json.dumps({eps[0]["episode"]: {"valid": False, "flags": 0, "reason": "чтение файла"}}))
    with pytest.raises(ValueError, match="отклонений без решения 1"):
        runs.report("r")                           # решение принято по другому числу отклонений
    (d / "audit_decisions.json").write_text(json.dumps({eps[0]["episode"]: {"valid": False, "flags": 1, "reason": "чтение"}}))
    rows = {r["episode"]: r for r in runs.report("r")}
    assert not rows[eps[0]["episode"]]["correct"]["1e-06"] and rows[eps[0]["episode"]]["raw"]["1e-06"]
    assert not rows[eps[-1]["episode"]]["correct"]["1e-06"] and rows[eps[1]["episode"]]["correct"]["1e-06"]
    assert not any(rows[eps[k]["episode"]]["correct"]["1e-06"] for k in (2, 3))      # сбой программы и превышение времени
    with (d / "journal.jsonl").open("a") as f:
        f.write(json.dumps({"episode": eps[1]["episode"], "op": "problem"}) + "\n")
    with pytest.raises(ValueError, match="повторите audit"):
        runs.report("r")


def _rows(solver_opt, solver_ind, single_opt=0, single_ind=0):
    ok = lambda v: {str(t): v for t in TOLERANCES}  # noqa: E731
    return [{"dataset": d, "index": i, "condition": c, "correct": ok(i < k), "raw": ok(i < k), "valid": True, "answered": True, "runs": 1}
            for d, n, ks in (("optmath", 166, (single_opt, solver_opt)), ("industryor", 100, (single_ind, solver_ind)))
            for c, k in zip(("single", "solver"), ks, strict=True) for i in range(n)]


def test_hypotheses_thresholds():
    def ok(*a):
        t = analysis.tests(_rows(*a))
        return t["D1"]["confirmed"], t["D2"]["confirmed"], t["D3"]["confirmed"]
    assert ok(115, 70) == (True, False, True) and ok(114, 70)[0] is False      # первая ступень Холма: 0,0125
    assert ok(113, 78)[:2] == (True, True) and ok(112, 78)[:2] == (False, True)
    assert ok(120, 77)[:2] == (True, True) and ok(120, 76)[:2] == (True, False)
    assert ok(110, 70, 110, 70)[2] is False
    assert analysis.mcnemar(_rows(5, 0))["p"] == pytest.approx(1 / 32)
    lo, hi = analysis.interval(24, 25)
    assert lo == pytest.approx(0.7965, abs=1e-3) and hi == pytest.approx(0.999, abs=1e-3)
    s = analysis.summarize(_rows(100, 100))
    assert s["without_seen_item"]["D2"]["n"] == 99 and s["main"]["D2"]["k"] == 100
