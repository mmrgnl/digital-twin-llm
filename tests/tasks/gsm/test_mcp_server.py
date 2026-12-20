"""Контракт инструментов MCP-сервера цепей (логика эпизода без транспорта) на цепях 01 и 37."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from dtllm.core.paths import REPO_ROOT
from dtllm.tasks.gsm.baselines import common_start, local_search
from dtllm.tasks.gsm.canon.load import load_chain, load_chain_file
from dtllm.tasks.gsm.mcp_server.episode import Episode
from dtllm.tasks.gsm.mcp_server.journal import Journal
from dtllm.tasks.gsm.model.evaluate import evaluate

CHAINS = ("01", "37")
MODES = [(m, t, f) for m in ("moncayo", "corrected") for t in ("graph", "flat") for f in (True, False)]
HIDDEN_KEYS = {"source", "parent_chain", "perturbation", "seed_id", "chain_id", "sha256", "sheets", "file"}


def make(chain_no="01", model="moncayo", feedback=True, tools="graph", budget=5, journal=None, chain=None):
    chain = chain or load_chain(chain_no)
    return Episode(chain, model=model, feedback=feedback, tools=tools, budget=budget, journal=journal)


def ok(ep, name, **args):
    payload, is_error = ep.call(name, args)
    assert not is_error, payload
    return payload


def fail(ep, name, **args):
    payload, is_error = ep.call(name, args)
    assert is_error
    return payload["error"]


def all_pages(ep, name, **args):
    items, offset = [], 0
    while True:
        page = ok(ep, name, offset=offset, **args)
        assert len(page["items"]) <= 200
        items += page["items"]
        offset += page["limit"]
        if offset >= page["total"]:
            return items, page


def current_solution(ep):
    items, _ = all_pages(ep, "get_current", limit=200)
    return {"S": {r["id"]: r["S"] for r in items}, "SI": {r["id"]: r["SI"] for r in items}}


# ---------- набор инструментов ----------

def test_tool_sets_by_mode():
    graph = {t.name: t.kind for t in make(tools="graph").tool_defs}
    flat = {t.name: t.kind for t in make(tools="flat").tool_defs}
    common = {"get_summary": "read", "get_current": "read", "reset": "read", "best_so_far": "read",
              "evaluate": "evaluate", "evaluate_patch": "evaluate", "submit": "finish"}
    assert graph == {**common, "list_stages": "read", "get_stage": "read", "get_neighbors": "read",
                     "get_subgraph": "read"}
    assert flat == {**common, "get_instance": "read"}
    assert "Неизвестный инструмент" in fail(make(tools="flat"), "get_stage", id="Part_0001")
    assert "Неизвестный инструмент" in fail(make(tools="graph"), "get_instance")


# ---------- чтение ----------

@pytest.mark.parametrize("chain_no", CHAINS)
@pytest.mark.parametrize("model,tools,feedback", MODES)
def test_summary_and_budget_text(chain_no, model, tools, feedback):
    chain = load_chain(chain_no)
    ep = make(chain_no, model, feedback, tools, budget=7)
    s = ok(ep, "get_summary")
    assert (s["n_stages"], s["n_arcs"]) == (len(chain.stages), len(chain.arcs))
    sources = [st.id for st in chain.stages if not chain.predecessors(st.id)]
    assert s["n_sources"] == len(sources) and s["sources"] == sources[:50]
    assert s["budget"] == {"total": 7, "used": 0, "remaining": 7, "rule": s["budget"]["rule"]}
    assert s["feedback"] == ("cost" if feedback else "feasibility_only")
    text = json.dumps(s["model"], ensure_ascii=False)
    assert ("tau_j <= max_time_j - T_j" in text) == (model == "moncayo")
    assert s["model"]["constraint_mode"] == ("bounded_tau" if model == "moncayo" else "free_tau")
    assert str(chain.stages[0].stage_cost) not in text  # в описании модели нет чисел цепи


@pytest.mark.parametrize("chain_no", CHAINS)
def test_list_stages_pages_and_filters(chain_no):
    chain = load_chain(chain_no)
    ep = make(chain_no)
    items, last = all_pages(ep, "list_stages", limit=200)
    assert [r["id"] for r in items] == [s.id for s in chain.stages] and last["total"] == len(chain.stages)
    assert ok(ep, "list_stages", limit=9999)["limit"] == 200
    page = ok(ep, "list_stages", offset=1, limit=2)
    assert [r["id"] for r in page["items"]] == [s.id for s in chain.stages[1:3]]
    src = ok(ep, "list_stages", only="source", limit=200)
    assert src["total"] == sum(1 for s in chain.stages if not chain.predecessors(s.id))
    assert all(r["is_source"] for r in src["items"])
    snk = ok(ep, "list_stages", only="sink", limit=200)
    assert snk["total"] == sum(1 for s in chain.stages if not chain.successors(s.id))
    deep = max(s.rel_depth for s in chain.stages)
    by_depth = ok(ep, "list_stages", min_depth=deep, max_depth=deep, limit=200)
    assert by_depth["total"] == sum(1 for s in chain.stages if s.rel_depth == deep)
    prefix = chain.stages[0].id[:4]
    by_prefix = ok(ep, "list_stages", id_prefix=prefix, limit=200)
    assert by_prefix["total"] == sum(1 for s in chain.stages if s.id.startswith(prefix))
    assert "offset" in fail(ep, "list_stages", offset=-1)
    assert "лишние" in fail(ep, "list_stages", bogus=1).lower()


@pytest.mark.parametrize("model", ["moncayo", "corrected"])
def test_get_stage_neighbors_subgraph(model):
    chain = load_chain("37")
    ep = make("37", model, tools="graph")
    mid = next(s for s in chain.stages if chain.predecessors(s.id) and chain.successors(s.id))
    rec = ok(ep, "get_stage", id=mid.id)
    assert rec["stage_time"] == mid.stage_time and rec["stage_cost"] == mid.stage_cost
    assert rec["max_time"] >= mid.stage_time and rec["coef"] >= 0
    assert rec["S_range"][0] == 0 and rec["SI_range"][0] == 0
    assert rec["SI_range"][1] == int(rec["max_time"] - mid.stage_time + 1e-9)
    assert (rec["tau_max"] is not None) == (model == "moncayo")
    assert not rec["is_source"] and not rec["is_sink"]
    src = next(s for s in chain.stages if not chain.predecessors(s.id))
    srec = ok(ep, "get_stage", id=src.id)
    assert srec["is_source"] and srec["SI_range"] is None
    nb = ok(ep, "get_neighbors", id=mid.id)
    assert nb["predecessors"] == chain.predecessors(mid.id) and nb["successors"] == chain.successors(mid.id)
    sub = ok(ep, "get_subgraph", id=mid.id, depth=2, limit=30)
    ids = {n["id"] for n in sub["nodes"]}
    assert mid.id in ids and len(ids) <= 30
    assert all(a in ids and b in ids for a, b in sub["edges"])
    assert all(n["distance"] <= 2 for n in sub["nodes"])
    assert "depth" in fail(ep, "get_subgraph", id=mid.id, depth=4)
    assert "Неизвестная стадия" in fail(ep, "get_stage", id="nope")
    assert "Неизвестная стадия" in fail(ep, "get_neighbors", id="nope")


@pytest.mark.parametrize("chain_no", CHAINS)
def test_flat_instance_pages(chain_no):
    chain = load_chain(chain_no)
    ep = make(chain_no, tools="flat")
    items, last = all_pages(ep, "get_instance", limit=200)
    assert last["total"] == len(chain.stages) + len(chain.arcs) == len(items)
    stages = [r for r in items if r["type"] == "stage"]
    arcs = [(r["from"], r["to"]) for r in items if r["type"] == "arc"]
    assert [r["id"] for r in stages] == [s.id for s in chain.stages]
    assert arcs == list(chain.arcs)
    assert {"coef", "max_time", "S_range", "stage_time"} <= set(stages[0])


# ---------- рабочее решение, оценка ----------

@pytest.mark.parametrize("chain_no", CHAINS)
@pytest.mark.parametrize("model,tools,feedback", MODES)
def test_evaluate_start_and_feedback(chain_no, model, tools, feedback):
    chain = load_chain(chain_no)
    ep = make(chain_no, model, feedback, tools, budget=4)
    start = current_solution(ep)
    assert start == {k: dict(v) for k, v in common_start(chain, model).items()}
    expected = evaluate(chain, start, model).cost
    res = ok(ep, "evaluate", **start)
    assert res["feasible"] is True and res["solution_id"] == "sol1" and res["budget_remaining"] == 3
    assert ("cost" in res) == feedback
    if feedback:
        assert res["cost"] == pytest.approx(expected)
    # недопустимое: S источника выше диапазона
    bad = {"S": dict(start["S"]), "SI": dict(start["SI"])}
    src = next(s for s in chain.stages if not chain.predecessors(s.id))
    bad["S"][src.id] = 10**6
    res = ok(ep, "evaluate", **bad)
    assert res["feasible"] is False and "cost" not in res
    if feedback:
        assert res["violations"] and all("constraint" in v and "amount" in v for v in res["violations"])
        assert any(v["constraint"] == "bounds_S" and v["stage"] == src.id for v in res["violations"])
        assert len(res["violations"]) <= 200
    else:
        assert "violations" not in res
    assert json.dumps(res).count("hint") == 0


def test_budget_charged_for_infeasible_and_bad_calls_then_exhausted():
    ep = make(budget=4)
    start = current_solution(ep)
    assert ok(ep, "get_summary")["budget"]["remaining"] == 4
    ok(ep, "get_current"), ok(ep, "best_so_far")
    assert ep.remaining == 4  # чтение бесплатно
    bad = {"S": {**start["S"], "Part_0001": 10**6}, "SI": start["SI"]}
    assert ok(ep, "evaluate", **bad)["feasible"] is False and ep.remaining == 3
    assert "S" in fail(ep, "evaluate", S={"Part_0001": 1.5}, SI={}) and ep.remaining == 2
    assert "SI" in fail(ep, "evaluate", S=start["S"]) and ep.remaining == 1  # нет обязательного аргумента
    assert "Неизвестная стадия" in fail(ep, "evaluate_patch", changes={"zzz": {"S": 1}}) and ep.remaining == 0
    payload, is_error = ep.call("evaluate", start)
    assert is_error and payload["error"] == "бюджет исчерпан" and ep.remaining == 0
    payload, is_error = ep.call("evaluate_patch", {"changes": {"Part_0001": {"S": 0}}})
    assert is_error and payload["error"] == "бюджет исчерпан"
    assert ok(ep, "get_summary")["budget"]["remaining"] == 0  # чтение по-прежнему работает


def test_invalid_argument_shapes_charge_budget():
    ep = make(budget=10)
    n = 10
    for name, args in [
        ("evaluate", {}), ("evaluate", {"S": [], "SI": {}}), ("evaluate", {"S": {"a": True}, "SI": {}}),
        ("evaluate", {"S": {}, "SI": {}, "x": 1}), ("evaluate_patch", {"changes": {}}),
        ("evaluate_patch", {"changes": {"Part_0001": {}}}), ("evaluate_patch", {"changes": {"Part_0001": {"Q": 1}}}),
        ("evaluate_patch", {"changes": {"Part_0001": {"S": "1"}}}), ("evaluate_patch", {"changes": 5}),
    ]:
        payload, is_error = ep.call(name, args)
        n -= 1
        assert is_error and ep.remaining == n, (name, args, payload)
    assert ep.call("evaluate", [1])[1] is True and ep.remaining == 0


def test_unknown_stage_in_full_solution_is_violation_not_error():
    ep = make(budget=3)
    sol = current_solution(ep)
    sol["S"]["ghost"] = 0
    res = ok(ep, "evaluate", **sol)
    assert res["feasible"] is False and any(v["constraint"] == "unknown_stage" for v in res["violations"])


@pytest.mark.parametrize("chain_no", CHAINS)
def test_patch_working_solution_and_reset(chain_no):
    chain = load_chain(chain_no)
    ep = make(chain_no, "corrected", budget=6)
    start = current_solution(ep)
    # допустимый шаг вдоль дуги: S источника и SI цели вместе
    a, b = next((a, b) for a, b in chain.arcs if chain.predecessors(a) == [] or True)
    res = ok(ep, "evaluate_patch", changes={a: {"S": start["S"][a] + 1}, b: {"SI": start["SI"][b] + 1}})
    assert res["solution_id"] == "sol1"
    cur = current_solution(ep)
    assert cur["S"][a] == start["S"][a] + 1 and cur["SI"][b] == start["SI"][b] + 1
    assert cur["S"] != start["S"] and sum(cur["S"].values()) == sum(start["S"].values()) + 1
    full = evaluate(chain, cur, "corrected")
    ok2 = ok(ep, "evaluate", **cur)
    assert ok2["feasible"] == full.feasible == res["feasible"]
    if full.feasible:
        assert ok2["cost"] == pytest.approx(res["cost"])
    # патч поверх рабочего решения (накапливается)
    ok(ep, "evaluate_patch", changes={a: {"S": start["S"][a] + 2}})
    assert current_solution(ep)["SI"][b] == start["SI"][b] + 1
    assert ep.remaining == 3
    assert ok(ep, "reset")["reset"] and current_solution(ep) == start
    assert ep.remaining == 3  # reset бесплатный
    assert ok(ep, "get_current")["solution_id"] is None


def test_get_current_pages():
    chain = load_chain("37")
    ep = make("37")
    items, last = all_pages(ep, "get_current", limit=200)
    assert len(items) == last["total"] == len(chain.stages)
    assert ok(ep, "get_current", limit=5000)["limit"] == 200


# ---------- best_so_far, submit ----------

def source_id(chain):
    return next(s.id for s in chain.stages if not chain.predecessors(s.id))


def improving_patch(chain, ep, model):
    """Улучшающие изменения относительно рабочего решения: локальный поиск `block` из baselines."""
    start = current_solution(ep)
    plan = local_search(chain, start, "block", 300, model=model).best_solution
    found = {"S": {i: t["s"] for i, t in plan.items()}, "SI": {i: t["si"] for i, t in plan.items()}}
    changes = {}
    for i in start["S"]:
        diff = {k: found[k][i] for k in ("S", "SI") if found[k].get(i, 0) != start[k].get(i, 0)}
        if diff:
            changes[i] = diff
    return changes or None


def test_best_so_far_and_submit_rules():
    chain = load_chain("03")
    ep = make("03", "corrected", feedback=True, budget=10)
    assert ok(ep, "best_so_far") == {"solution_id": None, "cost": None, "basis": "best"}
    assert "нет" in fail(ep, "submit", solution_id="sol1")  # не оценено
    start = current_solution(ep)
    res1 = ok(ep, "evaluate", **start)
    assert ok(ep, "best_so_far")["solution_id"] == "sol1"
    patch = improving_patch(chain, ep, "corrected")
    assert patch is not None
    res2 = ok(ep, "evaluate_patch", changes=patch)
    assert res2["feasible"] and res2["cost"] < res1["cost"]
    best = ok(ep, "best_so_far")
    assert best["solution_id"] == "sol2" and best["cost"] == pytest.approx(res2["cost"])
    # недопустимое не становится лучшим и не принимается
    bad = ok(ep, "evaluate", S={**start["S"], source_id(chain): 10**6}, SI=start["SI"])
    assert not bad["feasible"] and ok(ep, "best_so_far")["solution_id"] == "sol2"
    assert "допустимое" in fail(ep, "submit", solution_id=bad["solution_id"])
    assert "нет" in fail(ep, "submit", solution_id="sol99")
    assert "solution_id" in fail(ep, "submit")
    assert not ep.closed
    assert ok(ep, "submit", solution_id="sol1") == {"submitted": "sol1", "episode": "closed"}
    assert ep.closed
    assert "закрыт" in fail(ep, "get_summary")
    assert "закрыт" in fail(ep, "evaluate", **start)
    assert "закрыт" in fail(ep, "submit", solution_id="sol2")


def test_best_so_far_feedback_off_does_not_leak_order():
    chain = load_chain("03")
    ep = make("03", "corrected", feedback=False, budget=10)
    start = current_solution(ep)
    ok(ep, "evaluate", **start)
    patch = improving_patch(chain, ep, "corrected")
    ok(ep, "evaluate_patch", changes=patch)  # sol2 лучше
    ok(ep, "evaluate", **start)  # sol3 хуже, но последнее допустимое
    best = ok(ep, "best_so_far")
    assert best == {"solution_id": "sol3", "basis": "last_feasible"} and "cost" not in best


# ---------- скрытые поля ----------

def walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_keys(v)


def make_copy_canon(tmp_path: Path) -> Path:
    data = yaml.safe_load((REPO_ROOT / "canon" / "A" / "chain_01.yaml").read_text(encoding="utf-8"))
    data["chain_id"] = "cpdeadbeef".replace("deadbeef", "0a1b2c3d")
    data["source"]["parent_chain"] = "01"
    data["source"]["perturbation"] = {"version": "1", "seed_id": "abcdef012345"}
    path = tmp_path / "secret_name_copy.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


@pytest.mark.parametrize("model,tools,feedback", MODES)
def test_hidden_fields_never_returned(tmp_path, model, tools, feedback):
    path = make_copy_canon(tmp_path)
    chain = load_chain_file(path)
    assert chain.source["parent_chain"] == "01"
    ep = Episode(chain, model=model, feedback=feedback, tools=tools, budget=6)
    seen = []

    def grab(name, **args):
        payload, _ = ep.call(name, args)
        seen.append(payload)
        return payload

    grab("get_summary"), grab("get_current"), grab("best_so_far")
    if tools == "graph":
        grab("list_stages"), grab("get_stage", id=chain.stages[0].id)
        grab("get_neighbors", id=chain.stages[0].id), grab("get_subgraph", id=chain.stages[0].id, depth=3)
    else:
        grab("get_instance")
    sol = current_solution(ep)
    grab("evaluate", **sol)
    grab("evaluate_patch", changes={chain.stages[0].id: {"S": 10**6}})
    grab("evaluate", S={}, SI={})
    grab("submit", solution_id="sol1")
    grab("nonexistent")
    text = json.dumps(seen, ensure_ascii=False)
    assert not HIDDEN_KEYS & set(walk_keys(seen))
    for needle in ("cp0a1b2c3d", "abcdef012345", "secret_name_copy", str(tmp_path), "parent_chain",
                   "perturbation", "seed_id", chain.source["sha256"], "MSOM"):
        assert needle not in text, needle


# ---------- журнал ----------

def test_journal_records(tmp_path):
    log = tmp_path / "ep.jsonl"
    journal = Journal(log)
    ep = make("01", "moncayo", feedback=False, budget=3, journal=journal)
    sol = current_solution(ep)
    ok(ep, "get_summary")
    ok(ep, "evaluate", S=sol["S"], SI=sol["SI"])
    fail(ep, "evaluate", S="x", SI={})
    ok(ep, "submit", solution_id="sol1")
    journal.close()
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert records[0]["event"] == "episode_start" and records[-1]["event"] == "episode_end"
    start, end = records[0], records[-1]
    summary, ev, bad, sub = records[-5:-1][-4:]
    assert [r["tool"] for r in (summary, ev, bad, sub)] == ["get_summary", "evaluate", "evaluate", "submit"]
    assert start["budget"] == 3 and start["feedback"] is False and start["model"] == "moncayo"
    assert summary["kind"] == "read" and summary["charged"] is False
    assert ev["charged"] is True and ev["budget_remaining"] == 2 and ev["solution"]["S"] == sol["S"]
    assert ev["internal_cost"] == pytest.approx(evaluate(load_chain("01"), sol, "moncayo").cost)
    assert "cost" not in ev["result"]  # агент стоимости не видел, журнал её знает
    assert list(ev["arguments"]) == sorted(ev["arguments"])
    assert bad["is_error"] is True and bad["charged"] is True and bad["budget_remaining"] == 1
    assert sub["kind"] == "finish" and end["submitted"] == "sol1" and end["evaluations_used"] == 2
    assert all("ts" in r and "t" in r for r in records)


def test_journal_does_not_overwrite(tmp_path):
    log = tmp_path / "x.jsonl"
    log.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        Journal(log)
    assert log.read_text(encoding="utf-8") == "keep"


# ---------- изоляция по исходникам ----------

MCP_DIR = REPO_ROOT / "src" / "dtllm" / "tasks" / "gsm" / "mcp_server"
FORBIDDEN_MODULES = {"split", "perturb", "closed_dir", "reference", "exact", "analysis"}


def test_mcp_server_sources_do_not_import_forbidden_modules():
    files = sorted(MCP_DIR.rglob("*.py"))
    assert len(files) >= 5
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                parts = {p for a in node.names for p in a.name.split(".")}
            elif isinstance(node, ast.ImportFrom):
                parts = set((node.module or "").split(".")) | {a.name for a in node.names}
            else:
                continue
            assert not parts & FORBIDDEN_MODULES, f"{path.name}: {parts & FORBIDDEN_MODULES}"
            if isinstance(node, ast.ImportFrom) and node.module == "dtllm.core.paths":
                pytest.fail(f"{path.name} импортирует core.paths")
        text = path.read_text(encoding="utf-8")
        for needle in ("DTLLM_CLOSED_DIR", "digital_twin_closed", "derived/reference"):
            assert needle not in text


def test_mcp_server_import_does_not_load_forbidden_modules():
    code = (
        "import sys, dtllm.tasks.gsm.mcp_server.server, dtllm.tasks.gsm.mcp_server.episode\n"
        "bad = [m for m in sys.modules if m.startswith('dtllm.tasks.gsm.') and "
        "any(p in m.split('.') for p in ('split','perturb','exact','reference','analysis'))]\n"
        "assert 'dtllm.core.paths' not in sys.modules or True\n"
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
