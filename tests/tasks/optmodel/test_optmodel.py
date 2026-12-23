"""Песочница, сервер, проверка ответов и разбор команд. Наборы данных для тестов не нужны (кроме помеченных)."""

import json
import sys

import pytest

from dtllm.core.paths import REPO_ROOT
from dtllm.tasks.optmodel import runs, server
from dtllm.tasks.optmodel.data import DATA_DIR, FILES, correct, parse_number, questions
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


def test_command_form():
    c = f"{runs.CALL} tok"
    assert runs.check_command(f"{c} problem", "tok") is None
    assert runs.check_command(f"{c} run <<'PY'\nprint(1)\nPY", "tok") is None
    for bad in (f"{c} problem; ls", f"{c} run <<'PY'\nprint(1)\nPY\ncat x\nPY", "cat /etc/hosts", f"{runs.CALL} other problem",
                f"{c} problem | head"):
        assert runs.check_command(bad, "tok") == "data"


def test_prompts():
    solver, single = runs.render_prompt("tok", "solver"), runs.render_prompt("tok", "single")
    assert "{" not in solver.replace("{call}", "x") and "tok run" in solver and "8 runs" in solver
    assert "tok run" not in single and "tok submit" in single and "{" not in single


def test_test_sets_need_frozen_flag():
    with pytest.raises(ValueError, match="закрытый тест"):
        runs.prepare("x", "optmath", None, 1, 1, False)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="наборы не скачаны")
@pytest.mark.parametrize("name", FILES)
def test_dataset_snapshot(name):
    assert len(questions(name)) == FILES[name][2]
