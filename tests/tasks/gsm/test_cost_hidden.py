"""A-v2, скрытая стоимость (cost_info = full | form | hidden): сервер, промпт v4, план, манифест, workflow."""

import json
import re
from pathlib import Path

import pytest

from dtllm.core.paths import REPO_ROOT
from dtllm.tasks.gsm.baselines import common_start
from dtllm.tasks.gsm.canon.load import load_chain
from dtllm.tasks.gsm.mcp_command import server_argv
from dtllm.tasks.gsm.mcp_server import server as server_mod
from dtllm.tasks.gsm.mcp_server.episode import Episode
from dtllm.tasks.gsm.mcp_server.tools import tool_defs
from dtllm.tasks.gsm.model.derived import compute_derived
from dtllm.tasks.gsm.model.evaluate import MODELS
from dtllm.tasks.gsm.runs import prompt as prompt_mod
from dtllm.tasks.gsm.runs import workflow_script as wf
from dtllm.tasks.gsm.runs.collect import agent_label
from dtllm.tasks.gsm.runs.plan import PlanError, load_plan, parse_plan
from dtllm.tasks.gsm.runs.prepare import plan_grid
from dtllm.tasks.gsm.runs.variants import VARIANTS

from .golden_dump import dump_answers
from .test_runs import daemon, layout  # noqa: F401  (фикстуры)

CHAINS = ("01", "14", "37")   # цепи tune
WRAP = "/private/tmp/dtllm-agent/ep"

# sha256 ответов всех инструментов в режиме full, снятые на коде A-v1 (HEAD до появления cost_info)
GOLDEN_FULL = {
    ("01", "moncayo"): "acaab748484201ee92e33aebc00427820a61b0dc94a1393c4a28493beace406a",
    ("01", "corrected"): "9b419bccb4609a0ba0f0822b108bb03c3d9a1d9e2918681e149a6d731b9de1c3",
    ("14", "moncayo"): "86b46757dcb891acdc3dcad0fce627e390c794f650c44e121a59944478bb3b9f",
    ("14", "corrected"): "6bd1d7aea81a38481f4e9600bfd887196113cb25bdfc2a06890991f10e68f322",
    ("37", "moncayo"): "04dff524377f9d809e7b9c8144de3f7dbeca5995622a0a0b4e309ce3dd68c57f",
    ("37", "corrected"): "dfa7552e1cfc1994cc3db6c63738553c04bb8224550bcb486ec9245884a08c17",
}

# ключи, из которых вычисляется стоимость или раскрывается граница модели оценки
FORBIDDEN_KEYS = {"stage_cost", "avg_demand", "std_dev_demand", "service_level", "stage_time_std", "coef", "cum_cost",
                  "cum_std", "z", "tau_max", "constraint_mode", "holding_cost", "holding_rate"}
READ_TOOLS = ("get_summary", "list_stages", "get_stage", "get_neighbors", "get_subgraph", "get_current", "reset",
              "best_so_far")


def _walk(obj, keys: set, numbers: list, texts: list):
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(k)
            _walk(v, keys, numbers, texts)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _walk(v, keys, numbers, texts)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        numbers.append(float(obj))
    elif isinstance(obj, str):
        texts.append(obj)


def _all_answers(chain, model: str, mode: str, tools: str = "graph") -> list[dict]:
    """Ответы всех инструментов (чтение по всем стадиям, оценка, патч, best_so_far, submit) и описания инструментов."""
    ep = Episode(chain, model=model, tools=tools, budget=6, cost_info=mode)
    out: list = [{"tools": [{"name": t.name, "description": t.description, "schema": t.schema} for t in ep.tool_defs]}]

    def call(name, **args):
        payload, _ = ep.call(name, args)
        out.append({"name": name, "payload": payload})
        return payload

    call("get_summary")
    ids = [s.id for s in chain.stages]
    if tools == "graph":
        call("list_stages", limit=200)
        for sid in ids:
            call("get_stage", id=sid)
            call("get_neighbors", id=sid)
        call("get_subgraph", id=ids[0], depth=3, limit=200)
    else:
        total = call("get_instance", limit=1)["total"]
        for off in range(0, total, 200):
            call("get_instance", offset=off, limit=200)
    call("get_current", limit=200)
    call("best_so_far")
    start = common_start(chain, model)
    sol = call("evaluate", S=start["S"], SI=start["SI"])
    bad = {k: v + 10**6 for k, v in start["S"].items()}
    call("evaluate", S=bad, SI=start["SI"])
    call("evaluate_patch", changes={ids[-1]: {"S": 0}})
    call("best_so_far")
    call("reset")
    call("submit", solution_id=sol["solution_id"])
    return out


# ---------- full = A-v1 побайтно ----------

@pytest.mark.parametrize("no,model", sorted(GOLDEN_FULL))
def test_full_mode_bytes_unchanged(no, model):
    chain = load_chain(no)
    got = dump_answers(lambda ch, m: Episode(ch, model=m, budget=5), chain, model)
    assert got == GOLDEN_FULL[(no, model)]
    explicit = dump_answers(lambda ch, m: Episode(ch, model=m, budget=5, cost_info="full"), chain, model)
    assert explicit == got


def test_full_tool_defs_identical_and_default_argv_unchanged():
    assert tool_defs("graph") == tool_defs("graph", "full")
    assert "--cost-info" not in server_argv("canon/A/chain_01.yaml", budget=5)
    assert server_argv("canon/A/chain_01.yaml", budget=5, cost_info="hidden")[-2:] == ["--cost-info", "hidden"]
    args = server_mod.build_parser().parse_args(["--canon", "x", "--budget", "3"])
    assert args.cost_info == "full"
    assert server_mod.build_parser().parse_args(["--canon", "x", "--budget", "3", "--cost-info", "form"]).cost_info == "form"


# ---------- hidden / form: в ответах нет данных стоимости ----------

@pytest.mark.parametrize("mode", ["hidden", "form"])
@pytest.mark.parametrize("no", CHAINS)
@pytest.mark.parametrize("model", ["moncayo", "corrected"])
@pytest.mark.parametrize("tools", ["graph", "flat"])
def test_hidden_modes_leak_no_cost_data(mode, no, model, tools):
    chain = load_chain(no)
    answers = _all_answers(chain, model, mode, tools)
    keys: set = set()
    numbers: list = []
    texts: list = []
    cost_values: list = []   # значения, возвращённые сервером как стоимость (разрешены)
    for a in answers:
        payload = a.get("payload")
        if isinstance(payload, dict) and "cost" in payload and a.get("name") in ("evaluate", "evaluate_patch", "best_so_far"):
            if isinstance(payload["cost"], (int, float)):
                cost_values.append(float(payload["cost"]))
            payload = {k: v for k, v in payload.items() if k != "cost"}
        _walk(payload if "payload" in a else a, keys, numbers, texts)
    assert not (keys & FORBIDDEN_KEYS), keys & FORBIDDEN_KEYS
    # ни одно нецелое число ответов не совпадает с коэффициентами, накопленными величинами и параметрами спроса
    d = compute_derived(chain, MODELS[model])
    secret = set()
    for i in d.coef:
        for v in (d.coef[i], d.cum_cost[i], d.cum_std[i]):
            secret.add(round(float(v), 9))
    for s in chain.stages:
        for v in (s.stage_cost, s.avg_demand, s.std_dev_demand, s.service_level, s.stage_time_std):
            if v is not None:
                secret.add(round(float(v), 9))
    secret.add(round(float(d.z), 9))
    legit = set()   # значения, которые ответы вправе содержать (сроки и max_time): совпадение с ними неразличимо
    for s_ in chain.stages:
        legit.update((round(float(s_.stage_time), 9), round(float(s_.max_service_time), 9),
                      round(float(d.max_time[s_.id]), 9)))
    secret = {v for v in secret if v != int(v) and v not in legit}   # целые совпадают со сроками и счётчиками случайно
    assert secret
    hits = [n for n in numbers if round(n, 9) in secret]
    assert not hits, hits[:5]
    flat_text = "\n".join(texts).lower()
    for word in ("coef", "holding", "cum_cost", "stage_cost", "std_dev", "service_level", "hidden_bound", "bounded_tau"):
        assert word not in flat_text, word
    assert "sqrt" not in flat_text or mode == "form"
    assert cost_values, "evaluate должен вернуть стоимость допустимого решения"


@pytest.mark.parametrize("mode", ["hidden", "form"])
def test_hidden_modes_do_not_reveal_evaluation_model(mode):
    """Все ответы инструментов чтения и описания инструментов одинаковы в moncayo и corrected."""
    for no in CHAINS:
        chain = load_chain(no)
        a = _all_answers(chain, "moncayo", mode)
        b = _all_answers(chain, "corrected", mode)
        reads = [x for x in a if x.get("name") in READ_TOOLS or "tools" in x]
        reads_b = [x for x in b if x.get("name") in READ_TOOLS or "tools" in x]
        # get_current и best_so_far зависят от общего старта (он одинаков по построению), сравниваем целиком
        assert json.dumps(reads, sort_keys=True) == json.dumps(reads_b, sort_keys=True)


def test_hidden_moncayo_bound_shows_only_as_violation():
    chain = load_chain("01")
    ep = Episode(chain, model="moncayo", budget=3, cost_info="hidden")
    summary, _ = ep.call("get_summary", {})
    text = json.dumps(summary, ensure_ascii=False)
    assert "Граница сети" not in text and "bounded" not in text and "free_tau" not in text
    # решение с tau выше границы moncayo: SI = верхняя граница диапазона, S = 0
    S, SI = {}, {}
    for s in chain.stages:
        st, _ = ep.call("get_stage", {"id": s.id})
        S[s.id] = 0
        SI[s.id] = st["SI_range"][1] if st["SI_range"] else 0
    res, _ = ep.call("evaluate", {"S": S, "SI": SI})
    assert not res["feasible"] and "cost" not in res
    assert res["violations_total"] > 0 and res["violations"]


def test_hidden_summary_texts_and_tool_descriptions():
    chain = load_chain("01")
    sums = {}
    for mode in ("hidden", "form"):
        ep = Episode(chain, budget=3, cost_info=mode)
        sums[mode], _ = ep.call("get_summary", {})
        for t in ep.tool_defs:
            assert "coef" not in t.description and "производные величины" not in t.description
    assert "неизвестная функция" in sums["hidden"]["model"]["cost"] and "sqrt" not in sums["hidden"]["model"]["cost"]
    assert "sqrt(tau_j)" in sums["form"]["model"]["cost"] and "скрытыми" in sums["form"]["model"]["cost"]
    for m in sums.values():
        joined = json.dumps(m["model"], ensure_ascii=False)
        assert "tau_j = SI_j + T_j - S_j >= 0" in joined and "S_i <= SI_j" in joined and "max_service_time" in joined
        assert "У источников SI_j = 0" in joined or "у источников SI_j = 0" in joined


def test_hidden_modes_need_feedback_and_valid_value():
    chain = load_chain("01")
    with pytest.raises(ValueError):
        Episode(chain, budget=3, feedback=False, cost_info="hidden")
    with pytest.raises(ValueError):
        Episode(chain, budget=3, cost_info="secret")
    with pytest.raises(ValueError):
        tool_defs("graph", "secret")
    Episode(chain, budget=3, feedback=False, cost_info="full")   # прежний режим допустим


def test_journal_marks_cost_info_only_when_not_full(tmp_path):
    from dtllm.tasks.gsm.mcp_server.journal import Journal
    chain = load_chain("01")
    for mode, present in (("full", False), ("hidden", True)):
        path = tmp_path / f"{mode}.jsonl"
        j = Journal(path)
        Episode(chain, budget=3, journal=j, cost_info=mode)
        j.close()
        start = json.loads(path.read_text().splitlines()[0])
        assert ("cost_info" in start) is present


# ---------- промпт v4 ----------

def test_prompt_v4_no_formulas_numbers_names():
    text = prompt_mod.template_text("agent_shell_v4")
    assert not re.search(r"\d", text) and len(text) <= prompt_mod.MAX_TEMPLATE_CHARS
    for banned in ("/", "tmp", ".venv", "derived", "data/", "Willems", "Moncayo", "Manuf", "Part_", "chain_", "Retail",
                   "sqrt", "coef", "формул", "по формулам", "собственный расчёт", "своим расчётом", "считай"):
        assert banned not in text, banned
    assert "{search_line}" in text and "{feedback_line}" in text and "{budget_line}" in text
    assert prompt_mod.template_sha256("agent_shell_v4") != prompt_mod.template_sha256("agent_shell_v3")


@pytest.mark.parametrize("cost_info", ["hidden", "form"])
def test_prompt_v4_render_consistent(cost_info):
    for name in ("V3", "V4"):
        v = VARIANTS[name]
        for k in (30, 7):
            r = prompt_mod.render_agent_prompt("TOK", name, v.budget(k), template="agent_shell_v4", call_prefix=WRAP,
                                               cost_info=cost_info)
            assert "{" not in r and "TOK tools" in r and f"{k} вызовов" in r and len(r) < 5000
            assert "только сервер" in r and "главный ресурс" in r and "evaluate_patch" in r
            assert "источник истины" not in r and "собственным расчётом" not in r and "по формулам" not in r
            assert "ровно одна попытка" not in r and "Оценка у тебя одна" not in r
            assert ("get_instance" in r) == (v.tools == "flat")
    # промпт не зависит от form/hidden: форму стоимости даёт сводка
    a = prompt_mod.render_agent_prompt("TOK", "V3", 30, template="agent_shell_v4", call_prefix=WRAP, cost_info="hidden")
    b = prompt_mod.render_agent_prompt("TOK", "V3", 30, template="agent_shell_v4", call_prefix=WRAP, cost_info="form")
    assert a == b


def test_prompt_v4_incompatible_combinations_raise():
    for name in ("V1", "V2"):   # одна оценка или без обратной связи: стоимости нет вовсе
        with pytest.raises(ValueError):
            prompt_mod.render_agent_prompt("T", name, 5, template="agent_shell_v4", call_prefix=WRAP, cost_info="hidden")
    with pytest.raises(ValueError):   # v4 без скрытия стоимости
        prompt_mod.render_agent_prompt("T", "V3", 5, template="agent_shell_v4", call_prefix=WRAP)
    for t in ("agent_shell_v2", "agent_shell_v3"):   # формулы в промпте, но стоимость скрыта
        with pytest.raises(ValueError):
            prompt_mod.render_agent_prompt("T", "V3", 5, template=t, call_prefix=WRAP, cost_info="hidden")


# ---------- план, манифест, workflow ----------

PLAN_BASE = "version: 1\ntemplate: agent_shell_v4\nitems:\n  - {{part: tune, budget_k: 5, variants: [{v}], agent_models: [a], cost_info: {c}}}\n"


def test_plan_cost_info_validation():
    p = parse_plan(PLAN_BASE.format(v="V3", c="hidden"))
    assert p.items[0].cost_info == "hidden" and p.template == "agent_shell_v4"
    assert parse_plan("version: 1\nitems: [{part: tune, budget_k: 5, variants: [V3], agent_models: [a]}]\n").items[0].cost_info == "full"
    for bad in (PLAN_BASE.format(v="V3", c="secret"), PLAN_BASE.format(v="V2", c="hidden"),
                PLAN_BASE.format(v="V1", c="form"), PLAN_BASE.format(v="V3", c="full"),
                "version: 1\nitems: [{part: tune, budget_k: 5, variants: [V3], agent_models: [a], cost_info: hidden}]\n",
                "version: 1\ntemplate: agent_shell_v3\nitems: [{part: tune, budget_k: 5, variants: [V3], agent_models: [a], cost_info: form}]\n"):
        with pytest.raises(PlanError):
            parse_plan(bad)
    # блок простых методов в плане со скрытой стоимостью допустим
    parse_plan("version: 1\ntemplate: agent_shell_v4\nitems:\n  - {part: tune, budget_k: 5, baselines: {methods: [single]}}\n")


def test_pilot_plan_hidden_dry_run():
    plan = load_plan(REPO_ROOT / "experiments" / "gsm" / "plan_pilot_tune_A_v2_hidden.yaml")
    assert (plan.template, plan.audit_rule, plan.wave) == ("agent_shell_v4", "v3", "v1")
    assert [(i.name, i.cost_info) for i in plan.items] == [("hidden_V3", "hidden"), ("form_V3", "form"), ("baselines_K30", "full")]
    assert all(i.part == "tune" and i.budget_k == 30 for i in plan.items)
    assert {a for i in plan.items for a in i.agent_models} == {"haiku", "sonnet"}
    assert all(i.repeats == 1 and i.variants in ((), ("V3",)) for i in plan.items)
    assert plan.items[2].baseline_seeds == (0, 1, 2) and "coordinate_descent" in plan.items[2].baseline_methods
    grid = plan_grid(plan)
    assert grid["episodes_total"] == 60 and grid["missing_canon_files"] == 0
    assert {c["cost_info"] for c in grid["cells"]} == {"hidden", "form"}
    assert grid["baseline_runs"] > 0 and grid["template"] == "agent_shell_v4"


def test_a_v1_plan_default_cost_info_full():
    plan = load_plan(REPO_ROOT / "experiments" / "gsm" / "plan_test_A_v1.yaml")
    assert all(i.cost_info == "full" for i in plan.items)


def test_agent_label_keeps_modes_apart():
    assert agent_label("V3", "haiku") == "agent_V3_haiku" == agent_label("V3", "haiku", "full")
    assert agent_label("V3", "haiku", "hidden") != agent_label("V3", "haiku", "form")


def _manifest(modes=("hidden", "form")):
    eps = []
    for i, mode in enumerate(modes):
        eps.append({"episode": f"ep{i + 1:04d}", "token": f"-Tok{i:02d}_" + "aB9-_" * 5 + f"{i:02d}", "variant": "V3",
                    "agent_model": "haiku", "budget": 30, "cost_info": mode})
    return {"run_id": "r", "prompt_template": "agent_shell_v4", "socket": None, "episodes": eps}


def test_workflow_script_carries_cost_info():
    manifest = _manifest()
    data = wf.build_data(manifest, call_prefix=WRAP)
    assert [e["cost_info"] for e in data["episodes"]] == ["hidden", "form"]
    for e, src in zip(data["episodes"], manifest["episodes"]):
        tpl = next(t["text"] for t in data["templates"] if t["key"] == e["template_key"])
        assert tpl.replace("{TOKEN}", e["token"]) == prompt_mod.render_agent_prompt(
            e["token"], "V3", 30, call_prefix=WRAP, template="agent_shell_v4", cost_info=src["cost_info"])
    bad = _manifest(("full",))   # v4 с режимом full в манифесте — ошибка
    with pytest.raises(ValueError):
        wf.build_data(bad, call_prefix=WRAP)


def test_prompt_cli_reads_cost_info_from_manifest(tmp_path, monkeypatch):
    import contextlib
    import io

    from dtllm.tasks.gsm.split.layout import Layout
    lay = Layout(tmp_path / "derived", tmp_path / "closed")
    run = lay.derived / "experiments" / "gsm" / "r"
    run.mkdir(parents=True)
    manifest = _manifest()
    (run / "episodes.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(Layout, "default", classmethod(lambda cls: lay))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert prompt_mod.main(["--run-id", "r", "--token=" + manifest["episodes"][1]["token"], "--call-prefix", WRAP]) == 0
    assert "только сервер" in buf.getvalue()


def test_prepare_registers_cost_info(layout, daemon):  # noqa: F811
    from dtllm.core.episodes.protocol import request
    from dtllm.tasks.gsm.paths import DERIVED_DIR
    from dtllm.tasks.gsm.runs.prepare import prepare
    if not (DERIVED_DIR / "reference" / "A" / "exact").exists():
        pytest.skip("нет derived")
    plan = parse_plan("""
template: agent_shell_v4
audit_rule: v3
version: 1
items:
  - {name: h, part: tune, units: ["01"], variants: [V3], agent_models: [stub], budget_k: 4, cost_info: hidden}
  - {name: f, part: tune, units: ["01"], variants: [V3], agent_models: [stub], budget_k: 4, cost_info: form}
""")
    manifest = prepare(plan, "ci2", layout=layout, socket=daemon)
    eps = manifest["episodes"]
    assert [e["cost_info"] for e in eps] == ["hidden", "form"] and manifest["prompt_template"] == "agent_shell_v4"
    try:
        for e in eps:   # сервер запущен с нужным режимом: сводка совпадает с режимом
            argv_log = Path(e["log"]).with_suffix(".driver.jsonl")
            assert argv_log.parent.exists()
        import subprocess
        import sys
        for e, word in zip(eps, ("неизвестная функция", "скрытыми")):
            r = subprocess.run([sys.executable, "-m", "dtllm.core.episodes.call", e["token"], "get_summary", "{}"],
                               capture_output=True, text=True, env={**__import__("os").environ, "DTLLM_EPISODES_SOCKET": daemon},
                               timeout=60)
            assert word in r.stdout, r.stderr
    finally:
        for e in eps:
            request(daemon, {"op": "close", "token": e["token"]}, timeout=30)
