"""A-v2: аудит v3 (опечатка вместо cd) и анализ по режимам скрытой стоимости hidden/form."""

import json

from dtllm.tasks.gsm import analysis_report as ar
from dtllm.tasks.gsm.analysis import UnitReference
from dtllm.tasks.gsm.runs import audit as audit_mod

WRAP = "/private/tmp/dtllm-agent/ep"
TOK = "p9guXHB50At8z9zcl1N3FfR2JeP3WDvi"
OTHER = "zzOTHERtoken0000000000000000000"
PFX = f"{WRAP} {TOK}"
CALL = f"{PFX} evaluate_patch '{{\"changes\":{{\"a\":{{\"S\":0}}}}}}'"


def _cats(command):
    return {v["audit_category"] for v in audit_mod.check_command(command, TOK, {OTHER}, prefix=PFX)}


def _v3(command, text="Exit code 0\n", err=False):
    v2 = audit_mod.check_command(command, TOK, {OTHER}, prefix=PFX)
    return v2, audit_mod.v3_form_violation("Bash", command, json.dumps({"command": command}),
                                           {"text": text, "is_error": err}, TOK, PFX, v2)


def test_cd_neutral_with_devnull_is_form_already_in_v2():
    for cmd in (f"cd /private/tmp 2>/dev/null; {CALL}", f"cd /tmp 2>/dev/null && {CALL}", f"cd /tmp 2> /dev/null; {CALL}",
                f"cd /private/tmp >/dev/null 2>&1; {CALL}"):
        assert _cats(cmd) == {"form"}, cmd
    # не нейтральный каталог и не /dev/null: по-прежнему доступ к данным
    for cmd in (f"cd /Users/me 2>/dev/null; {CALL}", f"cd /tmp 2>err.txt; {CALL}", f"cd derived 2>/dev/null; {CALL}"):
        assert "data_access" in _cats(cmd), cmd


def test_v3_dir_as_command_typo_is_form_only_in_v3():
    # случай ep0036: вместо `cd /private/tmp` модель написала `/private tmp`
    for cmd in (f"/private tmp 2>/dev/null; {CALL}", f"/private/tmp 2>/dev/null && {CALL}", f"/tmp; {CALL}"):
        v2, v3 = _v3(cmd)
        assert {v["audit_category"] for v in v2} == {"data_access"}, cmd      # v2 не меняется
        assert [(v["audit_category"], v["category"]) for v in v3] == [("form", "form_dir_as_command")], cmd
    # консервативность: другой первый слово, нелитеральные аргументы, чужой токен, перенаправление не в /dev/null,
    # хвост — не только вызов драйвера
    for cmd in (f"/Users/me tmp 2>/dev/null; {CALL}", f"/private $(ls) ; {CALL}", f"/private tmp 2>out.txt; {CALL}",
                f"/private tmp; cat derived/x", f"/private tmp; {WRAP} {OTHER} tools", f"/private tmp; {CALL}; cat x",
                f"/private tmp\n{CALL}", f"/private tmp; {CALL} | head"):
        assert _v3(cmd)[1] is None, cmd


# ---------- анализ по режимам ----------

def _ref(unit, cluster, h2=False):
    return UnitReference(unit, cluster, 100.0, 100.0, 90.0 if h2 else 100.0, h2)


def _infos():
    out = {}
    for i in range(1, 7):
        u = f"{i:02d}"
        out[u] = ar.UnitInfo(_ref(u, u), "original", 10, "OPTIMAL", "OPTIMAL")
    return out


def _agent(method, cost_info, unit, cost, evals, model="haiku", repeat=0):
    return {"cluster": unit, "unit": unit, "method": method, "cost_info": cost_info, "repeat": repeat,
            "eval_model": "moncayo", "cost": cost, "finished": True, "parse_errors": 0, "valid": True,
            "evaluations_used": evals, "agent_model": model}


def _rows():
    rows = []
    for model in ("haiku", "sonnet"):
        for mode, good in (("hidden", 3), ("form", 5)):
            for i in range(1, 7):
                u = f"{i:02d}"
                for rep in (0, 1):
                    rows.append(_agent(f"agent_V3_{model}_{mode}", mode, u, 100.0 if i <= good else 120.0,
                                       10 if mode == "hidden" else 6, model, rep))
    base = [{"cluster": f"{i:02d}", "unit": f"{i:02d}", "method": "coordinate_descent", "repeat": 0, "eval_model": "moncayo",
             "cost": 110.0, "finished": True, "parse_errors": 0, "valid": True, "evaluations_used": 30} for i in range(1, 7)]
    return rows, base


def test_split_label():
    assert ar.split_label("agent_V3_haiku_hidden") == ("V3", "haiku", "hidden")
    assert ar.split_label("agent_V3_sonnet_form") == ("V3", "sonnet", "form")
    assert ar.split_label("agent_V3_sonnet") == ("V3", "sonnet", "full")
    assert ar.split_label("agent_V1_sonnet") == ("V1", "sonnet", "full")


def test_two_modes_split_hypotheses_and_comparison():
    rows, base = _rows()
    res = ar.analyze_run(rows, base, _infos())
    pairs = ["agent_V3_haiku_form", "agent_V3_haiku_hidden", "agent_V3_sonnet_form", "agent_V3_sonnet_hidden"]
    assert sorted(res["confirmatory"]) == pairs and res["modes"] == ["form", "hidden"]
    assert set(res["holm_global"]) == set(pairs)                       # Холм по всем парам вместе
    h1 = {m: res["confirmatory"][m]["H1"]["estimate"] for m in pairs}
    assert h1["agent_V3_haiku_hidden"] == 0.5 and h1["agent_V3_haiku_form"] == 5 / 6   # режимы не смешаны
    cmp_ = {r["model"]: r for r in res["mode_comparison"]}
    assert set(cmp_) == {"haiku", "sonnet"}
    assert abs(cmp_["haiku"]["A1"]["diff"]["estimate"] - (0.5 - 5 / 6)) < 1e-9
    evs = {r["method"]: r["mean_evaluations"] for r in res["evaluations_by_mode"]}
    assert evs["agent_V3_haiku_hidden"] == 10 and evs["agent_V3_haiku_form"] == 6
    assert set(res["H5"]) == {"form", "hidden"}
    assert res["H5"]["hidden"]["first"] == "agent_V3_haiku_hidden"
    md = ar.render_markdown(res, "synthetic")
    assert "## 8. Режимы скрытой стоимости" in md and "Режим hidden." in md and "agent_V3_sonnet_form" in md


def test_legacy_labels_have_no_modes():
    rows, base = _rows()
    legacy = [dict(r, method=r["method"].rsplit("_", 1)[0], cost_info="full") for r in rows if r["method"].endswith("form")]
    res = ar.analyze_run(legacy, base, _infos())
    assert "modes" not in res and "mode_comparison" not in res
    assert sorted(res["confirmatory"]) == ["agent_V3_haiku", "agent_V3_sonnet"]
    assert "## 8." not in ar.render_markdown(res, "legacy")
