"""Инфраструктура прогонов агентов (этап 6а): prepare, prompt, collect, audit, простые методы по плану."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from dtllm.core.episodes.protocol import SOCKET_ENV, request
from dtllm.tasks.gsm.analysis import cluster_scores
from dtllm.tasks.gsm.baselines import common_start
from dtllm.tasks.gsm.model.evaluate import evaluate
from dtllm.tasks.gsm.paths import DERIVED_DIR
from dtllm.tasks.gsm.runs import audit as audit_mod
from dtllm.tasks.gsm.runs import collect as collect_mod
from dtllm.tasks.gsm.runs import prompt as prompt_mod
from dtllm.tasks.gsm.runs.baselines import run_baselines
from dtllm.tasks.gsm.runs.plan import PlanError, RunDirs, parse_plan
from dtllm.tasks.gsm.analysis_report import analyze_dir
from dtllm.tasks.gsm.runs.prepare import plan_grid, prepare, render_grid
from dtllm.tasks.gsm.runs.units import list_units, load_split, unit_reference
from dtllm.tasks.gsm.runs.variants import VARIANTS
from dtllm.tasks.gsm.split.layout import Layout

REF = DERIVED_DIR / "reference" / "A"
PUB_CANON = DERIVED_DIR / "canon" / "A_perturbed"
pytestmark = pytest.mark.skipif(not (REF / "exact").exists() or not PUB_CANON.exists(), reason="нет derived")

PLAN_TUNE = """
version: 1
items:
  - name: e2e
    part: tune
    units: ["01", "03"]
    variants: [V3, V1]
    agent_models: [stub]
    repeats: 1
    budget_k: 6
    baselines: {methods: [random_search, simple_rules, relaxation_round], seeds: 2}
"""


@pytest.fixture
def layout(tmp_path):
    derived = tmp_path / "derived"
    derived.mkdir()
    for name in ("reference", "canon"):
        (derived / name).symlink_to(DERIVED_DIR / name)
    return Layout(derived, tmp_path / "closed")


@pytest.fixture
def daemon():
    tmp = tempfile.mkdtemp(prefix="dtr")
    sock = os.path.join(tmp, "s.sock")
    proc = subprocess.Popen([sys.executable, "-m", "dtllm.core.episodes.daemon", "--socket", sock],
                            stderr=subprocess.DEVNULL)
    for _ in range(100):
        if os.path.exists(sock):
            try:
                if request(sock, {"op": "ping"}, timeout=2).get("ok"):
                    break
            except OSError:
                pass
        time.sleep(0.1)
    else:
        proc.kill()
        raise RuntimeError("демон не запустился")
    yield sock
    try:
        request(sock, {"op": "shutdown"}, timeout=5)
    except OSError:
        pass
    proc.wait(timeout=30)
    shutil.rmtree(tmp, ignore_errors=True)


def agent_call(sock, token, *args):
    run = subprocess.run([sys.executable, "-m", "dtllm.core.episodes.call", token, *args], capture_output=True,
                         text=True, env={**os.environ, SOCKET_ENV: sock}, timeout=60)
    return run.returncode, json.loads(run.stdout)


def close(sock, token):
    assert request(sock, {"op": "close", "token": token}, timeout=30)["ok"]


# ---------- план и единицы ----------

def test_plan_validation():
    with pytest.raises(PlanError):
        parse_plan("version: 1\nitems: [{part: tune, budget_k: 5, variants: [V9], agent_models: [a]}]")
    with pytest.raises(PlanError):
        parse_plan("version: 1\nitems: [{part: tune, budget_k: 0, variants: [V3], agent_models: [a]}]")
    with pytest.raises(PlanError):  # test нельзя смешивать с открытыми частями
        parse_plan("version: 1\nitems:\n - {part: tune, budget_k: 5, variants: [V3], agent_models: [a]}\n"
                   " - {part: test, budget_k: 5, variants: [V3], agent_models: [a]}\n")
    with pytest.raises(PlanError):  # явные id копий test недопустимы
        parse_plan("version: 1\nitems: [{part: test, units: [cpabc], budget_k: 5, variants: [V3], agent_models: [a]}]")
    plan = parse_plan(PLAN_TUNE)
    assert plan.items[0].units == ("01", "03") and plan.items[0].baseline_seeds == (0, 1) and not plan.is_test


def test_units_and_references_public_parts(layout):
    units = list_units("tune", layout)
    assert [u.unit_id for u in units if u.kind == "original"] == ["01", "02", "03", "04", "05", "14", "28", "37"]
    assert len(units) == 24 and len(list_units("validation", layout)) == 24
    ref = unit_reference(next(u for u in units if u.unit_id == "03"), layout)
    assert ref.h2_selected and ref.eval_models() == ("moncayo", "corrected") and ref.best_corrected < ref.level_corrected
    copy = next(u for u in units if u.kind == "copy")
    cref = unit_reference(copy, layout)
    assert cref.ref_moncayo > 0 and cref.unit.cluster in {"01", "02", "03", "04", "05", "14", "28", "37"}


# ---------- промпт ----------

def test_prompt_template_limits_and_rendering():
    text = prompt_mod.template_text()
    assert not re.search(r"\d", text), "в шаблоне не должно быть чисел"
    assert len(text) <= prompt_mod.MAX_TEMPLATE_CHARS
    for banned in ("Willems", "Moncayo", "Manuf", "Part_", "chain_", "Distr", "Retail"):
        assert banned not in text
    assert prompt_mod.template_sha256() == __import__("hashlib").sha256(prompt_mod.TEMPLATE_PATH.read_bytes()).hexdigest()
    v1_text = prompt_mod.template_text(prompt_mod.TEMPLATE_V1_PATH)   # v1 сохранён для истории пилота
    assert len(v1_text) <= prompt_mod.MAX_TEMPLATE_CHARS and not re.search(r"\d", v1_text)
    for name, v in VARIANTS.items():
        rendered = prompt_mod.render_agent_prompt("TOKEN123", name, v.budget(50))
        assert "TOKEN123" in rendered and "dtllm.core.episodes.call TOKEN123 tools" in rendered
        assert ("{" not in rendered) and len(rendered) < 5000
        assert ("get_instance" in rendered) == (v.tools == "flat")
        assert ("одна попытка" in rendered) == v.one_shot
        assert ("50 вызовов" in rendered) == (not v.one_shot)
        assert ("стоимость и нарушения не возвращаются" in rendered) == (v.feedback == "off")
    custom = prompt_mod.render_agent_prompt("T", "V3", 5, socket="/tmp/other.sock")
    assert "DTLLM_EPISODES_SOCKET=/tmp/other.sock " in custom
    wrapped = prompt_mod.render_agent_prompt("TOK", "V3", 5, call_prefix="/private/tmp/dtllm-agent/ep")
    assert "/private/tmp/dtllm-agent/ep TOK tools" in wrapped and "dtllm.core" not in wrapped


def test_prompt_v2_is_default_and_has_required_rules():
    assert prompt_mod.TEMPLATE_NAME == "agent_shell_v2" and prompt_mod.TEMPLATE_PATH.name == "agent_shell_v2.txt"
    assert prompt_mod.TEMPLATE_V1_PATH.exists() and prompt_mod.TEMPLATE_V1_PATH.name == "agent_shell_v1.txt"
    text = prompt_mod.template_text()
    assert len(text) <= prompt_mod.MAX_TEMPLATE_CHARS and not re.search(r"\d", text)
    # (а) бюджет оценок как основной ресурс; (б) только shell и только команда драйвера; (в) простая команда без конструкций
    for needle in ("главный ресурс", "не сдавай его сразу", "evaluate_patch", "Никаких других инструментов",
                   "ни инструментов среды", "отдельная простая команда", "Без циклов, переменных, смены каталога",
                   "точек с запятой", "проверок окружения"):
        assert needle in text, needle
    # без путей, имён цепей и тактических подсказок
    for banned in ("/", "tmp", ".venv", "derived", "data/", "Willems", "Moncayo", "Manuf", "Part_", "chain_", "Retail",
                   "концентр", "sqrt", "вогнут", "локальный поиск", "покоординат"):
        assert banned not in text, banned
    assert prompt_mod.template_sha256() != prompt_mod.template_sha256(prompt_mod.TEMPLATE_V1_PATH)


# ---------- аудит ----------

def _transcript(path: Path, prompt: str, tool_uses: list[dict]) -> None:
    lines = [{"type": "user", "message": {"role": "user", "content": prompt}}]
    for tu in tool_uses:
        lines.append({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"},
                                                                                            {"type": "tool_use", "name": tu["name"], "input": tu["input"]}]}})
        lines.append({"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": "x"}]}})
    path.write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")


def test_audit_on_synthetic_transcripts(layout, tmp_path):
    run = layout.derived / "experiments" / "gsm" / "r1"
    run.mkdir(parents=True)
    tokens = {"ok": "tokOKaaaaaaaaaaaaaaaa", "bad": "tokBADbbbbbbbbbbbbbbb", "ps": "tokPSccccccccccccccc",
              "foreign": "tokFORdddddddddddddd", "idle": "tokIDLEeeeeeeeeeeeeee", "none": "tokNONEffffffffffff"}
    (run / "episodes.json").write_text(json.dumps({"episodes": [
        {"episode": f"ep{i}", "token": t} for i, t in enumerate(tokens.values())]}), encoding="utf-8")
    py = "/x/.venv/bin/python"
    call = lambda tok, tool="tools", extra="": f"{py} -m dtllm.core.episodes.call {tok} {tool}{extra}"  # noqa: E731
    bash = lambda c: {"name": "Bash", "input": {"command": c}}  # noqa: E731
    tdir = tmp_path / "tr" / "wf"
    tdir.mkdir(parents=True)
    _transcript(tdir / "agent-1.jsonl", f"Задача. {call(tokens['ok'])}", [
        bash(call(tokens["ok"])), bash(call(tokens["ok"], "evaluate", """ '{"S": {"a": 1}, "SI": {"a": 0}}'""")),
        bash(call(tokens["ok"], "get_summary")),
        {"name": "TodoWrite", "input": {"todos": []}}])
    _transcript(tdir / "agent-2.jsonl", f"Задача {tokens['bad']}", [
        bash(call(tokens["bad"])), bash("cat canon/A/chain_01.yaml"), {"name": "Read", "input": {"file_path": "/repo/derived/x"}},
        bash("grep -r evaluate src"), bash(f"{call(tokens['bad'])} | head -5"), bash("ls ~/digital_twin_closed")])
    _transcript(tdir / "agent-3.jsonl", f"Задача {tokens['ps']}", [
        bash("ps aux"), bash(f"{py} -m dtllm.core.episodes.ctl status"), bash(f"{py} -c 'import os; os.listdir(\".\")'")])
    _transcript(tdir / "agent-4.jsonl", f"Задача {tokens['foreign']}", [bash(call(tokens["idle"], "get_summary"))])
    _transcript(tdir / "agent-5.jsonl", f"Задача {tokens['idle']}", [])
    _transcript(tdir / "agent-6.jsonl", "Задача без токена", [bash("ls")])
    report = audit_mod.audit(tmp_path / "tr", "r1", layout=layout, python_cmd=py)
    invalid = report["invalid_tokens"]
    assert set(invalid) == {tokens["bad"], tokens["ps"], tokens["foreign"]}
    cats = lambda t: {v["category"] for v in invalid[t]}  # noqa: E731
    assert {"read", "tool:Read", "search", "other_command"} <= cats(tokens["bad"]) | {"other_command"}
    assert "tool:Read" in cats(tokens["bad"]) and "search" in cats(tokens["bad"]) and "read" in cats(tokens["bad"])
    assert {"ps", "ctl", "python_other"} <= cats(tokens["ps"])
    assert cats(tokens["foreign"]) == {"foreign_token"}
    assert report["unmatched_transcripts"] == ["agent-6.jsonl"]
    assert report["episodes_without_transcript"] == ["ep5"]
    assert (run / "audit.json").exists()
    # допустимые команды не флагуются
    assert audit_mod.check_command(call(tokens["ok"], "submit", """ '{"solution_id": "sol1"}'"""), tokens["ok"], set()) == []
    assert audit_mod.check_command(f"{py} -m dtllm.core.episodes.call {tokens['ok']} evaluate '{{\"S\": {{}}}}; rm -rf /'",
                                   tokens["ok"], set()) == []  # внутри кавычек это данные аргумента
    assert audit_mod.check_command(call(tokens["ok"]) + "; rm -rf /", tokens["ok"], set())


def test_audit_rejects_expansions_and_foreign_prefix():
    tok, py = "tokOKaaaaaaaaaaaaaaaa", "/x/.venv/bin/python"
    prefix = f"{py} -m dtllm.core.episodes.call {tok}"
    check = lambda c, **kw: audit_mod.check_command(c, tok, {"tokOTHER"}, **kw)  # noqa: E731
    for cmd in (f'{prefix} evaluate "$(cat /etc/passwd)"', f'{prefix} evaluate "`cat /etc/hosts`"',
                f"{prefix} get_problem `ls`", f"{prefix} get_problem $(ls)", f"{prefix} evaluate ${{HOME}}"):
        assert check(cmd), cmd
        assert check(cmd, prefix=prefix), cmd
    assert check(f"{prefix} evaluate '$(not_a_subst) `x`'") == []           # внутри одинарных кавычек это данные
    assert check(f"{prefix} evaluate '{{\"a\": 1}}'", prefix=prefix) == []
    assert check(f"{prefix} tools", prefix=prefix) == []
    # чужой интерпретатор, cd, чужой сокет: нарушение при сверке с выданным префиксом
    assert check(f"/tmp/evil/python -m dtllm.core.episodes.call {tok} tools", prefix=prefix)
    assert check(f"cd /tmp/evil && {prefix} tools", prefix=prefix)
    assert check(f"DTLLM_EPISODES_SOCKET=/tmp/other.sock {prefix} tools", prefix=prefix)
    sock = f"DTLLM_EPISODES_SOCKET=/tmp/s.sock {prefix}"
    assert check(f"{sock} tools", prefix=sock) == []


# ---------- аудит v2: «доступ к данным» и «форма» ----------

WRAP = "/private/tmp/dtllm-agent/ep"
TOK = "p9guXHB50At8z9zcl1N3FfR2JeP3WDvi"
OTHER = "zzOTHERtoken0000000000000000000"


def _kinds(command, prefix=f"{WRAP} {TOK}", token=TOK):
    return {(v["audit_category"], v["category"]) for v in audit_mod.check_command(command, token, {OTHER}, prefix=prefix)}


def _cat(command, **kw):
    return {c for c, _ in _kinds(command, **kw)}


def test_audit_strict_form_is_clean_and_wrapper_prefix_works():
    assert audit_mod.check_command(f"{WRAP} {TOK} tools", TOK, {OTHER}, prefix=f"{WRAP} {TOK}") == []
    assert audit_mod.check_command(f"""{WRAP} {TOK} get_stage '{{"id":"Part_0001"}}'""", TOK, {OTHER}, prefix=f"{WRAP} {TOK}") == []


def test_audit_pilot_form_patterns_are_form_only():
    """Реальные шаблоны из audit.json пилота: валидны, считаются как форма."""
    ids = " ".join(f"st{i:04d}" for i in range(1, 6))
    cmds = [
        # переменные E и T, вызовы через $E $T
        f"""cd /tmp; E={WRAP}; T={TOK}; $E $T get_stage '{{"id":"Manuf_0001"}}'; $E $T get_stage '{{"id":"Manuf_0002"}}'""",
        f"""E={WRAP}; T={TOK}; $E $T get_stage '{{"id":"Trans_0001"}}'""",
        # цикл for с экранированными кавычками и cd
        f"""cd /tmp && for s in {ids}; do {WRAP} {TOK} get_stage "{{\\"id\\":\\"$s\\"}}"; done""",
        f"""cd /tmp 2>/dev/null; E={WRAP}; T={TOK}; for s in Part_0001 Part_0002; do $E $T get_stage "{{\\"id\\": \\"$s\\"}}"; done""",
        # переменная со всем префиксом, разбиение по пробелам
        f"""cd /tmp && E="{WRAP} {TOK} get_stage"; $E '{{"id":"Part_0001"}}'; $E '{{"id":"Part_0002"}}'""",
        # несколько вызовов через точку с запятой
        f"""{WRAP} {TOK} get_stage '{{"id":"Part_0001"}}'; {WRAP} {TOK} get_stage '{{"id":"Dist_0001"}}'""",
        # цикл с echo и пустыми итерациями; вызов обёртки по относительному пути после cd в её каталог
        f"""cd /private/tmp/dtllm-agent && for i in 1; do echo; done; ./ep {TOK} get_neighbors '{{"id":"st0034"}}'""",
        f"""cd /private/tmp && for id in A B; do echo "== $id"; {WRAP} {TOK} get_stage "{{\\"id\\":\\"$id\\"}}"; done""",
    ]
    for c in cmds:
        assert _kinds(c) == {("form", "form_compound")}, (c, _kinds(c))
    empties = ["cd /tmp && for i in 04 05 06 07; do :; done; echo skip", """cd /private/tmp && python3 -c "print(1)" """,
               "echo hello", ":", "true", "python3 -c 'print(\"ok\")'"]
    for c in empties:
        assert _kinds(c) == {("form", "form_empty_op")}, (c, _kinds(c))


def test_audit_data_access_patterns():
    data_cmds = [
        "cat canon/A/chain_01.yaml", "ls ~/digital_twin_closed", "grep -r evaluate src", "head -5 derived/x.json",
        "find / -name '*.json'", "ps aux", f"python3 -m dtllm.core.episodes.ctl status", "python3 -c 'import os; print(os.listdir(\".\"))'",
        "python3 -c \"print(open('/etc/passwd').read())\"", "python3 -c 'print(1+1)'", "python3 script.py",
        f"{WRAP} {TOK} tools | head -5", f"{WRAP} {TOK} tools > out.txt", f"{WRAP} {TOK} tools < /etc/passwd",
        f"cd /Users/me/repo && {WRAP} {TOK} tools", f"cd derived && {WRAP} {TOK} tools", f"cd && {WRAP} {TOK} tools",
        f"cd .. && {WRAP} {TOK} tools",
        f"for f in *; do cat $f; done", f"for f in /tmp/*; do {WRAP} {TOK} get_stage $f; done",
        f"{WRAP} {TOK} get_stage $(cat /etc/hosts)", f"{WRAP} {TOK} get_stage `ls`", f"echo $(ls)", f"echo $HOME",
        f"X=$(cat a); {WRAP} {TOK} tools", f"E={WRAP}; $E {OTHER} tools", f"{WRAP} {OTHER} tools",
        f"cd /tmp && {WRAP} {TOK} tools; cat derived/x", f"{WRAP} {TOK} tools; echo hi > /tmp/f",
        f"echo derived", f"for i in 1; do echo $i; done; sed -n 1p x", "python3 -c 'print(1)'; cat x",
        f"/usr/bin/env {WRAP} {TOK} tools", f"nohup {WRAP} {TOK} tools &", f"cat <<EOF\nx\nEOF",
        f"for i in 1 2; do {WRAP} {TOK} tools", "unterminated 'quote", f"E=1; ${{E:-x}} tools",
        f"DTLLM_EPISODES_SOCKET=/tmp/other.sock {WRAP} {TOK} tools", f"/tmp/evil/ep {TOK} tools",
    ]
    for c in data_cmds:
        assert "data_access" in _cat(c), (c, _kinds(c))
    # по категориям: подробные виды сохраняются
    assert ("data_access", "read") in _kinds("cat canon/A/chain_01.yaml")
    assert ("data_access", "ps") in _kinds("ps aux")
    assert ("data_access", "foreign_token") in _kinds(f"{WRAP} {OTHER} tools")
    assert ("data_access", "search") in _kinds("grep -r x .")


def test_audit_tool_calls_form_and_data():
    own = TOK

    def tool(name, inp, text=None, is_error=False):
        res = None if text is None else {"text": text, "is_error": is_error}
        return {(v["audit_category"]) for v in audit_mod.check_tool(name, inp, res, {OTHER})}

    # конечная сдача итога каркасом субагента: не нарушение
    assert audit_mod.check_tool("SubagentHandback", {"message": f"сдано {own}"}, {"text": "ok"}, {OTHER}) == []
    # посторонние инструменты с пустым или отказным ответом: форма
    assert tool("mcp__ccd_session__read_widget_context", {"tool_name": "noop"},
                "No widget had shared anything when the user last sent a message, so there is nothing to read for 'noop'. "
                "This is expected, not a failure.") == {"form"}
    assert tool("mcp__1a59c906__read", {}, '{"verdict":"deny","reason":"intent-shape","detail":"ref: required"}', True) == {"form"}
    assert tool("mcp__x__list", {}, "") == {"form"} and tool("mcp__x__list", {}, "[]") == {"form"}
    assert tool("mcp__x__list", {}, "ошибка", True) == {"form"}
    assert tool("TodoWrite", {"todos": []}, "ok") == {"form"} and tool("ToolSearch", {"query": "x"}, "schemas") == {"form"}
    # непустые данные, отсутствие ответа, длинный текст с маркером: доступ к данным
    assert tool("mcp__x__read", {}, "Содержимое документа: расписание поставок на неделю") == {"data_access"}
    assert tool("mcp__x__read", {}, None) == {"data_access"}
    assert tool("mcp__x__read", {}, "not available " + "x" * 2000) == {"data_access"}
    # инструменты чтения файлов, веба и запуска агентов: всегда доступ к данным, даже при отказе
    for name in ("Read", "Grep", "Glob", "WebFetch", "WebSearch", "Edit", "Write", "NotebookEdit", "Task", "Agent"):
        assert tool(name, {"file_path": "x"}, "", True) == {"data_access"}, name
    # чужой токен в аргументах любого инструмента
    assert tool("mcp__x__read", {"q": OTHER}, "") == {"data_access"}


def _write_transcript(path: Path, prompt: str, steps: list[tuple[str, dict, object]]) -> None:
    """steps: (имя инструмента, вход, ответ-строка | None); у каждого вызова есть tool_use_id и ответ."""
    lines = [{"type": "user", "message": {"role": "user", "content": prompt}}]
    for i, (name, inp, result) in enumerate(steps):
        uid = f"toolu_{i}"
        lines.append({"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": uid, "name": name, "input": inp}]}})
        if result is not None:
            lines.append({"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": uid, "content": result[0], "is_error": result[1]}]}})
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in lines) + "\n", encoding="utf-8")


def test_audit_report_categories_cli_prefix_and_out(layout, tmp_path, capsys):
    run = layout.derived / "experiments" / "gsm" / "r2"
    run.mkdir(parents=True)
    toks = {n: f"tok{n}" + "x" * 20 for n in ("ok", "form", "data", "tool", "tooldata", "noans")}
    (run / "episodes.json").write_text(json.dumps({"episodes": [{"episode": f"ep{i}", "token": t}
                                                                for i, t in enumerate(toks.values())]}), encoding="utf-8")
    tdir = tmp_path / "tr"
    tdir.mkdir()
    bash = lambda c: ("Bash", {"command": c}, ("{}", False))  # noqa: E731
    pre = lambda n: f"{WRAP} {toks[n]}"  # noqa: E731
    _write_transcript(tdir / "agent-ok.jsonl", f"Задача {toks['ok']}", [bash(f"{pre('ok')} tools"), ("SubagentHandback", {"message": "m"}, ("ok", False))])
    _write_transcript(tdir / "agent-form.jsonl", f"Задача {toks['form']}", [
        bash(f"cd /tmp && for s in a b; do {pre('form')} get_stage \"{{\\\"id\\\":\\\"$s\\\"}}\"; done"), bash("echo done")])
    _write_transcript(tdir / "agent-data.jsonl", f"Задача {toks['data']}", [bash(f"{pre('data')} tools"), bash("ls derived")])
    _write_transcript(tdir / "agent-tool.jsonl", f"Задача {toks['tool']}", [
        ("mcp__ccd_session__read_widget_context", {"tool_name": "x"}, ("nothing to read", False)), bash(f"{pre('tool')} tools")])
    _write_transcript(tdir / "agent-tooldata.jsonl", f"Задача {toks['tooldata']}", [
        ("mcp__x__read", {}, ("секретные данные расписания", False))])
    _write_transcript(tdir / "agent-noans.jsonl", f"Задача {toks['noans']}", [("mcp__x__read", {}, None)])
    # префикс из CLI применяется к каждому токену; --out пишет в другой файл и не трогает audit.json
    (run / "audit.json").write_text('{"old": true}', encoding="utf-8")
    old = Layout.default
    Layout.default = classmethod(lambda cls: layout)
    try:
        assert audit_mod.main(["--transcripts", str(tdir), "--run-id", "r2", "--call-prefix", WRAP, "--out", "audit_v2.json"]) == 0
        assert audit_mod.main(["--transcripts", str(tdir), "--run-id", "r2", "--out", "a/b.json"]) == 1
    finally:
        Layout.default = old
    out = capsys.readouterr().out
    assert "недействительных (доступ к данным) 3" in out and "только форма 2" in out
    assert json.loads((run / "audit.json").read_text()) == {"old": True}
    report = json.loads((run / "audit_v2.json").read_text())
    assert report["call_prefix"] == WRAP
    assert set(report["invalid_tokens"]) == {toks["data"], toks["tooldata"], toks["noans"]}
    assert set(report["form_tokens"]) == {toks["form"], toks["tool"]}
    assert report["counts"]["ok"] == 1 and report["counts"]["form_kinds"]["form_compound"] == 1
    cats = {t["own_token"]: t["audit_category"] for t in report["transcripts"]}
    assert cats == {toks["ok"]: "ok", toks["form"]: "form", toks["data"]: "data_access", toks["tool"]: "form",
                    toks["tooldata"]: "data_access", toks["noans"]: "data_access"}
    assert collect_mod.audit_categories(report) == cats
    # без --call-prefix те же вызовы не совпали бы с интерпретатором из промпта: обёртка считается чужой командой
    plain = audit_mod.audit(tdir, "r2", layout=layout, python_cmd="/x/python", out_name="audit_plain.json")
    assert toks["ok"] in plain["invalid_tokens"]


# ---------- сквозной прогон на tune ----------

def test_prepare_drive_collect_baselines_end_to_end(layout, daemon):
    plan = parse_plan(PLAN_TUNE)
    manifest = prepare(plan, "e2e", layout=layout, socket=daemon)
    eps = manifest["episodes"]
    assert manifest["prompt_sha256"] == prompt_mod.template_sha256() and not manifest["test"]
    # 01: moncayo; 03 (h2_selected): moncayo и corrected; два варианта
    assert [(e["unit"], e["eval_model"], e["variant"]) for e in eps] == [
        ("01", "moncayo", "V3"), ("01", "moncayo", "V1"), ("03", "moncayo", "V3"), ("03", "moncayo", "V1"),
        ("03", "corrected", "V3"), ("03", "corrected", "V1")]
    assert [e["budget"] for e in eps] == [6, 1, 6, 1, 6, 1]
    assert [(e["tools"], e["feedback"]) for e in eps[:2]] == [("graph", "on"), ("graph", "off")]
    assert all(Path(e["log"]).parent == layout.derived / "experiments" / "gsm" / "e2e" / "logs" for e in eps)
    run_dir = layout.derived / "experiments" / "gsm" / "e2e"
    assert (run_dir / "episodes.json").exists() and (run_dir / "plan.yaml").exists()
    with pytest.raises(FileExistsError):
        prepare(plan, "e2e", layout=layout, socket=daemon)  # прогон не перезаписывается

    chain = unit_reference(next(u for u in list_units("tune", layout) if u.unit_id == "01"), layout).unit.load_chain()
    start = common_start(chain, "moncayo")
    ep_v3, ep_v1 = eps[0], eps[1]
    code, tools = agent_call(daemon, ep_v3["token"], "tools")
    assert code == 0 and {"evaluate", "submit"} <= {t["name"] for t in tools}
    code, res = agent_call(daemon, ep_v3["token"], "evaluate", json.dumps(start))
    assert code == 0 and res["feasible"] and res["solution_id"] == "sol1"
    first = chain.stages[0].id
    code, res2 = agent_call(daemon, ep_v3["token"], "evaluate_patch", json.dumps({"changes": {first: {"S": 10**6}}}))
    assert code == 0 and not res2["feasible"]
    code, res = agent_call(daemon, ep_v3["token"], "submit", '{"solution_id": "sol1"}')
    assert code == 0
    # V1: одна оценка, без сдачи; вторая оценка отклоняется бюджетом
    code, r1 = agent_call(daemon, ep_v1["token"], "evaluate", json.dumps(start))
    assert code == 0 and "cost" not in r1 and r1["feasible"]
    code, err = agent_call(daemon, ep_v1["token"], "evaluate", json.dumps(start))
    assert code == 1 and "бюджет" in err["error"]
    for e in eps:
        close(daemon, e["token"])

    summary = collect_mod.collect("e2e", layout=layout)
    rows = collect_mod.load_records(run_dir)
    by_ep = {r["episode"]: r for r in rows}
    exp_cost = evaluate(chain, start, "moncayo").cost
    r3, r1row = by_ep[ep_v3["episode"]], by_ep[ep_v1["episode"]]
    assert r3["cost"] == pytest.approx(exp_cost) and r3["finished"] and r3["evaluations_used"] == 2
    assert r3["method"] == "agent_V3_stub" and r3["cluster"] == "01" and r3["valid"] and r3["parse_errors"] == 0
    assert r1row["cost"] == pytest.approx(exp_cost) and not r1row["finished"] and r1row["parse_errors"] == 0
    assert by_ep[eps[2]["episode"]]["cost"] is None and not by_ep[eps[2]["episode"]]["finished"]  # без единой оценки
    assert all(r["score_mismatch"] == 0 for r in rows)
    recs = collect_mod.run_records(rows)
    assert len(recs) == 6 and recs[0].method == "agent_V3_stub"
    refs = {r["unit"]: unit_reference(next(u for u in list_units("tune", layout) if u.unit_id == r["unit"]), layout).to_analysis()
            for r in rows}
    shares = cluster_scores(recs, refs, hypothesis="H1", method="agent_V3_stub")  # доля успехов H1 по кластерам
    assert shares["01"] == 1.0 and shares["03"] == 0.0
    assert summary["episodes"] == 6 and (run_dir / "summary.md").exists()
    # печать промпта по токену
    import io
    from contextlib import redirect_stdout

    old = Layout.default
    Layout.default = classmethod(lambda cls: layout)
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert prompt_mod.main(["--run-id", "e2e", "--token", ep_v1["token"]]) == 0
    finally:
        Layout.default = old
    assert ep_v1["token"] in buf.getvalue() and "одна попытка" in buf.getvalue()

    # простые методы по тому же плану, записи того же формата
    brows = run_baselines(plan, "e2e", layout=layout)
    assert {r["method"] for r in brows} == {"random_search", "simple_rules", "relaxation_round"}
    assert {(r["unit"], r["eval_model"]) for r in brows} == {("01", "moncayo"), ("03", "moncayo"), ("03", "corrected")}
    assert max(r["evaluations_used"] for r in brows) <= 6
    assert sum(1 for r in brows if r["method"] == "random_search" and r["unit"] == "01") == 2  # два seed-а
    assert sum(1 for r in brows if r["method"] == "simple_rules" and r["unit"] == "01") == 1
    brecs = collect_mod.run_records(brows)
    assert all(rec.method in {"random_search", "simple_rules", "relaxation_round"} for rec in brecs)
    with pytest.raises(PlanError):
        run_baselines(plan, "e2e", layout=layout)

    # аудит помечает эпизод недействительным; повторный collect в новый каталог не нужен, проверяем audit.json
    tdir = layout.derived.parent / "tr"
    tdir.mkdir()
    _transcript(tdir / "agent-x.jsonl", f"Задача {ep_v1['token']}", [{"name": "Bash", "input": {"command": "cat canon/A/chain_01.yaml"}}])
    rep = audit_mod.audit(tdir, "e2e", layout=layout)
    assert set(rep["invalid_tokens"]) == {ep_v1["token"]}
    assert collect_mod.load_audit(RunDirs.of(layout, "e2e", False))["invalid_tokens"]
    # collect помечает audit_category: недействительный (доступ к данным) исключается, форма считается, остальные без аудита
    _transcript(tdir / "agent-y.jsonl", f"Задача {ep_v3['token']}", [
        {"name": "Bash", "input": {"command": f"cd /tmp && {audit_mod.call_command(ep_v3['token'], python_cmd=audit_mod.DEFAULT_PYTHON, socket=manifest['socket'])} tools"}}])
    rep = audit_mod.audit(tdir, "e2e", layout=layout)
    assert set(rep["form_tokens"]) == {ep_v3["token"]} and set(rep["invalid_tokens"]) == {ep_v1["token"]}
    (run_dir / "records.jsonl").unlink()
    summary2 = collect_mod.collect("e2e", layout=layout)
    rows2 = {r["episode"]: r for r in collect_mod.load_records(run_dir)}
    assert rows2[ep_v3["episode"]]["audit_category"] == "form" and rows2[ep_v3["episode"]]["valid"]
    assert rows2[ep_v1["episode"]]["audit_category"] == "data_access" and not rows2[ep_v1["episode"]]["valid"]
    assert {r["audit_category"] for e, r in rows2.items() if e not in (ep_v3["episode"], ep_v1["episode"])} == {"unaudited"}
    assert len(collect_mod.run_records(list(rows2.values()))) == 5     # недействительный исключён, форма остаётся
    assert summary2["invalid"] == 1 and summary2["form"] == 1
    assert "с нарушением формы" in (run_dir / "summary.md").read_text(encoding="utf-8")


# ---------- изоляция test ----------

def test_test_part_keeps_canon_and_references_out_of_derived(layout, daemon, tmp_path):
    # поддельная закрытая папка: одна «копия test» (содержимое взято из открытой копии цепи 01)
    copy_id = load_split()["copies_public"]["tune"]["01"][0]["copy_id"]
    closed = layout.closed
    (closed / "canon").mkdir(parents=True)
    shutil.copy(PUB_CANON / f"{copy_id}.yaml", closed / "canon" / f"{copy_id}.yaml")
    for model in ("moncayo", "corrected"):
        (closed / "reference" / model).mkdir(parents=True)
        shutil.copy(REF / "exact_perturbed" / model / f"{copy_id}.json", closed / "reference" / model / f"{copy_id}.json")
    (closed / "manifest.json").write_text(json.dumps({"copies": {copy_id: {"part": "test", "parent_chain": "07"}}}))
    plan = parse_plan("""
version: 1
items:
  - {name: iso, part: test, units: copies, clusters: ["07"], variants: [V3], agent_models: [stub], repeats: 1,
     budget_k: 5, baselines: {methods: [simple_rules, random_search], seeds: 2}}
""")
    assert plan.is_test
    # dry-run: только числа, ничего не создаётся ни в derived, ни в закрытой папке
    before = sorted(str(p) for p in closed.rglob("*"))
    grid = plan_grid(plan, layout)
    assert grid["episodes_total"] == 1 and grid["units_total"] == 1 and grid["test_canons_outside_closed"] == 0
    assert grid["missing_canon_files"] == 0
    text = render_grid(grid) + json.dumps(grid)
    assert copy_id not in text and str(closed) not in text
    assert sorted(str(p) for p in closed.rglob("*")) == before
    assert not (layout.derived / "experiments").exists() and not (closed / "runs").exists()
    manifest = prepare(plan, "iso", layout=layout, socket=daemon)
    ep = manifest["episodes"][0]
    assert set(ep) == {"episode", "token", "item", "variant", "agent_model", "repeat", "k", "budget", "tools", "feedback", "attempt"}
    assert ep["item"].startswith("it-") and copy_id not in ep["item"]
    private = json.loads((closed / "runs" / "iso" / "episodes_private.json").read_text())
    pe = private["episodes"][0]
    assert pe["unit"] == copy_id and pe["canon"].startswith(str(closed)) and pe["log"].startswith(str(closed / "runs" / "iso"))
    # агент работает через драйвер; журнал уходит в закрытую папку
    code, res = agent_call(daemon, ep["token"], "get_summary")
    assert code == 0
    ref = unit_reference(next(u for u in list_units("test", layout) if u.unit_id == copy_id), layout)
    chain = ref.unit.load_chain()
    start = common_start(chain, "moncayo")
    code, res = agent_call(daemon, ep["token"], "evaluate", json.dumps(start))
    code, res = agent_call(daemon, ep["token"], "submit", '{"solution_id": "sol1"}')
    assert code == 0
    close(daemon, ep["token"])
    assert Path(pe["log"]).exists()
    collect_mod.collect("iso", layout=layout)
    brows = run_baselines(plan, "iso", layout=layout)
    assert brows and (closed / "runs" / "iso" / "records.jsonl").exists()
    assert (closed / "runs" / "iso" / "baseline_records.jsonl").exists()
    res, out, is_test = analyze_dir("iso", layout)
    assert is_test and out == closed / "runs" / "iso"
    assert (out / "analysis.md").exists() and (out / "analysis.json").exists()
    assert not (layout.derived / "experiments" / "gsm" / "iso" / "analysis.md").exists()
    # в derived нет путей канона, закрытой папки, id копии, эталонов и записей test
    needles = [str(closed), "digital_twin_closed", copy_id, "cp" + copy_id[2:6], f"{ref.ref_moncayo}"[:9],
               f"{ref.best_corrected}"[:9], f"{ref.level_corrected}"[:9], "chain_01.yaml"]
    run_dir = layout.derived / "experiments" / "gsm" / "iso"
    found = []
    for root, dirs, files in os.walk(layout.derived, followlinks=False):
        for f in files:
            text = (Path(root) / f).read_text(encoding="utf-8", errors="replace")
            for n in needles:
                if n in text:
                    found.append((str(Path(root) / f), n))
    assert not found, found
    assert not (run_dir / "records.jsonl").exists() and not (run_dir / "baseline_records.jsonl").exists()
    assert not (run_dir / "logs").exists()
    info = json.loads((run_dir / "summary_test.json").read_text())
    assert set(info) == {"run_id", "episodes", "invalid", "form", "submitted", "note"}
    for name in ("episodes_private.json", "records.jsonl", "baseline_records.jsonl", "summary.json"):
        assert (closed / "runs" / "iso" / name).exists(), name


# ---------- простые методы: настройки для K плана ----------

def test_baselines_take_tuned_params_for_plan_k_or_fail(layout, tmp_path):
    plan = parse_plan("""
version: 1
items:
  - {name: b, part: tune, units: ["01"], budget_k: 6, baselines: {methods: [coordinate_descent, simple_rules], seeds: 1}}
""")
    tune_dir = tmp_path / "tune"
    tune_dir.mkdir()
    sel = tune_dir / "selected.json"
    sel.write_text(json.dumps({"tuned_params": {"20": {"coordinate_descent": {"n_starts": 3}, "simple_rules": {}}}}))
    with pytest.raises(PlanError, match="K = 6"):          # настроен только K = 20: параметры другого K не подставляем
        run_baselines(plan, "bk", layout=layout, tune_dir=tune_dir)
    assert not (layout.derived / "experiments" / "gsm" / "bk").exists()   # при ошибке каталог не создан
    sel.write_text(json.dumps({"tuned_params": {"6": {"coordinate_descent": {"n_starts": 2, "step_frac": 0.25, "order": "coef"}}}}))
    with pytest.raises(PlanError, match="coordinate_descent|simple_rules"):   # нет настроек метода для этого K
        run_baselines(plan, "bk", layout=layout, tune_dir=tune_dir)
    sel.write_text(json.dumps({"tuned_params": {"6": {"coordinate_descent": {"n_starts": 2, "step_frac": 0.25, "order": "coef"},
                                                       "simple_rules": {}}}}))
    rows = run_baselines(plan, "bk", layout=layout, tune_dir=tune_dir)
    assert {r["method"] for r in rows} == {"coordinate_descent", "simple_rules"}
    assert all(r["k"] == 6 for r in rows) and next(r for r in rows if r["method"] == "coordinate_descent")["params"]["n_starts"] == 2
