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
from dtllm.tasks.gsm.runs.prepare import prepare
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
        bash("ps aux"), bash(f"{py} -m dtllm.core.episodes.ctl status"), bash(f"{py} -c 'print(1)'")])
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
    assert set(info) == {"run_id", "episodes", "invalid", "submitted", "note"}
    for name in ("episodes_private.json", "records.jsonl", "baseline_records.jsonl", "summary.json"):
        assert (closed / "runs" / "iso" / name).exists(), name
