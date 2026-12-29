"""Контракт инструментов MCP-сервера C (логика эпизода без транспорта)."""

import json
import random
import subprocess
import sys

import pytest

from dtllm.tasks.ihtc.mcp_server.diagnose import cost_items, violation_items
from dtllm.tasks.ihtc.mcp_server.episode import MAX_ANSWER, Episode, load_instance
from dtllm.tasks.ihtc.mcp_server.journal import Journal
from dtllm.tasks.ihtc.model import Instance, Solution, evaluate
from dtllm.tasks.ihtc.model.nursing import evaluate_plan
from dtllm.tasks.ihtc.model.start import start_plan
from dtllm.tasks.ihtc.paths import CANON_C_DIR

from .conftest import make_data, patient

TOY = CANON_C_DIR / "toy.yaml"
SMALL01 = CANON_C_DIR / "small01.yaml"
SMALL02 = CANON_C_DIR / "small02.yaml"
HIDDEN = ("instance_id", "toy", "small0", "canon", ".yaml", "/users", "seed", "proven", "optim", "оптим",
          "эталон", "bound", "нижн", "schema_version", "family")


def ok(ep, name, **args):
    payload, is_error = ep.call(name, args)
    assert not is_error, payload
    return payload


def fail(ep, name, **args):
    payload, is_error = ep.call(name, args)
    assert is_error
    return payload["error"]


def random_changes(inst, rng, k=None):
    """Случайные изменения: день обычно в окне, изредка вне его; часть пациентов не принимается."""
    out = []
    for x in rng.sample(inst.patients, k or rng.randint(1, len(inst.patients))):
        if rng.random() < 0.15:
            out.append({"patient": x.id, "skip": True})
            continue
        last = inst.last_day(inst.patient_index[x.id])
        inside = rng.random() < 0.9 and x.release <= last
        out.append({"patient": x.id, "day": rng.randint(x.release, last) if inside else rng.randrange(inst.days),
                    "room": rng.choice(inst.room_ids), "theater": rng.choice(inst.theater_ids)})
    return out


def sums(items, names):
    return {k: sum(i.amount for i in items if i.kind == k) for k in names}


def tight_data():
    """Тесный искусственный случай: легко получить все виды нарушений по палатам, времени и окну."""
    patients = [patient("p0", mandatory=True, surgery_duration=100),
                patient("p1", gender="B", age_group="elderly", surgery_duration=90, surgeon_id="s1"),
                patient("p2", incompatible_room_ids=["r0"], surgery_duration=80),
                patient("p3", surgery_release_day=1, age_group="infant", skill_level_required=[2] * 4,
                        workload_produced=[9] * 4)]
    data = make_data(patients)
    data["rooms"][0]["capacity"] = 1
    shifts = data["nurses"][0]["working_shifts"]  # повтор смен удваивает перегрузку
    data["nurses"][0]["working_shifts"] = [*shifts, *({**s, "max_load": 3} for s in shifts[:4])]
    return data


@pytest.mark.parametrize("source", ["tight", "toy", "small01", "small02"])
def test_items_sum_to_evaluator(source):
    inst = Instance(tight_data()) if source == "tight" else load_instance(CANON_C_DIR / f"{source}.yaml")
    rng = random.Random(7)
    kinds = set()
    for _ in range(150):
        sol = Solution()
        for p in range(len(inst.patients)):
            if rng.random() < 0.8:
                sol.patients[p] = (rng.randrange(inst.days), rng.randrange(len(inst.room_ids)),
                                   rng.randrange(len(inst.theater_ids)))
        # любые расстановки: с пропусками, повторами и неработающими медсёстрами
        sol.nurses = [(rng.randrange(len(inst.nurses)), rng.randrange(inst.shifts), rng.randrange(len(inst.room_ids)))
                      for _ in range(rng.randint(0, 2 * inst.shifts))]
        ev = evaluate(inst, sol)
        v, c = violation_items(inst, sol), cost_items(inst, sol)
        assert sums(v, ev.violations) == ev.violations
        assert sums(c, ev.costs) == ev.costs
        kinds |= {i.kind for i in v} | {i.kind for i in c}
    if source == "tight":
        assert len(kinds) == 17


@pytest.mark.parametrize("canon", [TOY, SMALL01, SMALL02])
def test_answers_match_evaluator_and_stay_compact(canon):
    inst = load_instance(canon)
    ep = Episode(inst, budget=40)
    rng = random.Random(3)
    plans = {"start": start_plan(inst)}
    best = evaluate_plan(inst, plans["start"]).evaluation.total_cost
    seen = set()
    for n in range(40):
        base = rng.choice(["best", "start", "current"])
        changes = random_changes(inst, rng, k=1 if n % 2 else None)
        if n % 2:
            base = "best"
        r, is_error = ep.call("evaluate", {"base": base, "changes": changes})
        if is_error:  # один пациент не из base без всех полей здесь невозможен
            raise AssertionError(r)
        plan = dict(plans[r["base"]])
        for c in changes:
            p = inst.patient_index[c["patient"]]
            if c.get("skip"):
                plan.pop(p, None)
            else:
                plan[p] = (c["day"], inst.room_index[c["room"]], inst.theater_index[c["theater"]])
        plans[r["solution_id"]] = plan
        result = evaluate_plan(inst, plan)
        ev = result.evaluation
        assert r["feasible"] == ev.feasible and len(json.dumps(r, ensure_ascii=False)) <= MAX_ANSWER
        seen.add(ev.feasible)
        if ev.feasible:
            assert r["cost"] == ev.total_cost
            assert r["vs_best"] == ev.total_cost - best
            best = min(best, ev.total_cost)
            assert {k: s for k, _, _, s in r["breakdown"]["rows"]} == ev.weighted
            assert sum(row[5] for row in r["sources"]["rows"]) + r["sources_rest_sum"] == ev.total_cost
            shown = {row[0] for row in r["sources"]["rows"]}
            full = {k for k, value in ev.weighted.items() if value}
            assert shown == full or len(json.dumps(r, ensure_ascii=False)) > 0.8 * MAX_ANSWER  # укорочен
        else:
            assert "cost" not in r and "breakdown" not in r
            assert r["violations_total"] == ev.total_violations
            assert r["violations_by_kind"] == {k: v for k, v in ev.violations.items() if v}
            full = violation_items(inst, result.solution)
            assert len(r["violations"]["rows"]) + r["violations_omitted"] == len(full)
            if not r["violations_omitted"]:
                assert sum(row[4] for row in r["violations"]["rows"]) == ev.total_violations
        assert r["best_cost"] == best
    assert False in seen
    if canon == TOY:
        assert True in seen


def test_problem_is_complete_and_readable_in_one_call():
    inst = load_instance(SMALL02)
    ep = Episode(inst, budget=30)
    p = ok(ep, "get_problem")
    assert p["days"] == inst.days and p["budget"]["remaining"] == 30
    assert list(p["weights"].values()) == list(inst.weights)
    cols = p["patients"]["columns"]
    rows = [dict(zip(cols, r)) for r in p["patients"]["rows"]]
    assert [r["id"] for r in rows] == [x.id for x in inst.patients]
    for r, x in zip(rows, inst.patients):
        assert (r["release"], r["minutes"], r["los"], bool(r["mandatory"])) == (x.release, x.duration, x.los,
                                                                                x.mandatory)
        assert [int(ch) for ch in r["skill"]] == list(x.skill) and [int(ch) for ch in r["load"]] == list(x.workload)
    assert len(p["occupants"]["rows"]) == len(inst.occupants)
    assert p["start"]["cost"] == evaluate_plan(inst, start_plan(inst)).evaluation.total_cost
    assert len(json.dumps(p, ensure_ascii=False)) < 6000
    assert len(ok(ep, "get_nurses")["rows"]) == len(inst.nurses)
    assert ep.remaining == 30


def test_budget_and_arguments():
    ep = Episode(load_instance(TOY), budget=8)
    skip = {"changes": [{"patient": "p0", "skip": True}]}
    bad = [{}, {"changes": []}, {"changes": [{"patient": "zz", "skip": True}]},
           {"changes": [{"patient": "p0", "day": 99}]}, {"changes": [{"patient": "p0", "room": "r9"}]},
           {"changes": [{"patient": "p0"}], "base": "sol9"}]
    for i, args in enumerate(bad):
        assert fail(ep, "evaluate", **args)
        assert ep.remaining == 7 - i
    payload, is_error = ep.call("evaluate", [1])
    assert is_error and payload["budget_remaining"] == 1
    assert ok(ep, "evaluate", **skip)["budget_remaining"] == 0
    assert fail(ep, "evaluate", **skip) == "бюджет исчерпан" and ep.remaining == 0
    assert ok(ep, "history")["rows"][0][0] == "start"
    assert ok(ep, "submit", solution_id="start")["submitted"] == "start"


def test_change_rules_and_plan():
    inst = load_instance(TOY)
    ep = Episode(inst, budget=20)
    ok(ep, "evaluate", changes=[{"patient": "p0", "skip": True}])
    assert "все три поля" in fail(ep, "evaluate", base="sol1", changes=[{"patient": "p0", "day": 3}])
    assert "вместе со skip" in fail(ep, "evaluate", changes=[{"patient": "p0", "skip": True, "day": 1}])
    assert "дважды" in fail(ep, "evaluate", changes=[{"patient": "p1", "skip": True}] * 2)
    assert "задай" in fail(ep, "evaluate", changes=[{"patient": "p1", "skip": False}])
    start = {r[0]: r[1:] for r in ok(ep, "get_plan", which="start")["assignments"]["rows"]}
    moved = next(pid for pid, row in start.items() if row[0] is not None)
    r = ok(ep, "evaluate", base="start", changes=[{"patient": moved, "day": start[moved][0]}])
    assert r["cost"] == ok(ep, "get_plan", which="start")["cost"] and r["vs_base"] == 0
    cur = ok(ep, "get_plan", which="current")
    assert cur["solution_id"] == r["solution_id"] and {x[0]: x[1:] for x in cur["assignments"]["rows"]} == start
    assert ok(ep, "get_plan")["solution_id"] == "start"  # равная стоимость лучшее не меняет
    assert "Нет такого решения" in fail(ep, "get_plan", which="sol99")
    people = {pid for row in cur["rooms_by_day"]["rows"] for day in row[2] for pid in day.split()}
    assert {o.id for o in inst.occupants} <= people and moved in people


def test_no_leaks_in_any_answer_or_error():
    for canon in (TOY, SMALL01):
        ep = Episode(load_instance(canon), budget=6,
                     canon_info={"canon_path": str(canon), "canon_sha256": "x"})
        answers = [ep.call(n, a)[0] for n, a in (
            ("get_problem", {}), ("get_nurses", {}), ("get_plan", {}), ("get_plan", {"which": "start"}),
            ("history", {}), ("evaluate", {"changes": [{"patient": ep._inst.patients[0].id, "skip": True}]}),
            ("evaluate", {"changes": "x"}), ("get_plan", {"which": "current"}), ("get_plan", {"which": 5}),
            ("get_problem", {"a": 1}), ("nothing", {}), ("submit", {"solution_id": "sol9"}),
            ("submit", {"solution_id": "start"}), ("get_problem", {}))]
        blob = json.dumps([answers, [(t.name, t.description, t.schema) for t in ep.tool_defs]],
                          ensure_ascii=False).lower()
        for needle in HIDDEN:
            assert needle not in blob, needle


def test_same_calls_same_bytes():
    def run():
        ep = Episode(load_instance(SMALL02), budget=5)
        rng = random.Random(5)
        calls = [("get_problem", {}), *[("evaluate", {"changes": random_changes(ep._inst, rng, 2)})
                                        for _ in range(4)], ("get_plan", {"which": "current"}), ("history", {})]
        return [json.dumps(ep.call(n, a), ensure_ascii=False) for n, a in calls]

    assert run() == run()


def test_submit_rules_and_journal(tmp_path):
    inst = load_instance(TOY)
    log = tmp_path / "ep.jsonl"
    journal = Journal(log)
    ep = Episode(inst, budget=4, journal=journal)
    mandatory_or_all = [{"patient": x.id, "day": 0, "room": "r0", "theater": "t0"} for x in inst.patients]
    bad = ok(ep, "evaluate", base="start", changes=mandatory_or_all)
    assert not bad["feasible"]
    good = ok(ep, "evaluate", base="start", changes=[{"patient": "p0", "skip": True}])
    assert "такого решения нет" in fail(ep, "submit", solution_id="sol9")
    assert "только допустимое" in fail(ep, "submit", solution_id="sol1")
    assert ok(ep, "submit", solution_id=good["solution_id"]) == {"submitted": "sol2", "cost": good["cost"],
                                                                 "episode": "closed"}
    assert "закрыт" in fail(ep, "get_problem")
    journal.close()
    records = [json.loads(line) for line in log.read_text().splitlines()]
    end = [r for r in records if r["event"] == "episode_end"]
    assert records[0]["event"] == "episode_start" and records[0]["start"]["solution"]["patients"]
    assert len(end) == 1 and end[0]["submitted"] == "sol2" and end[0]["evaluations_used"] == 2
    calls = [r for r in records if r["event"] == "call"]
    scored = [r for r in calls if r["tool"] == "evaluate"]
    assert all({"solution", "nursing_proven", "eval_seconds", "internal_cost"} <= set(r) for r in scored)
    assert scored[1]["internal_cost"] == good["cost"] and scored[1]["solution"]["nurses"]
    cost, solution = ep.best_solution()
    assert evaluate(inst, Solution.from_json(inst, solution)).total_cost == cost


def test_server_modules_do_not_import_private_layers():
    code = ("import sys; import dtllm.tasks.ihtc.mcp_server.server;"
            "bad=[m for m in sys.modules if m.startswith(tuple('dtllm.tasks.ihtc.'+x for x in"
            "('split','exact','generate','search','validator','units','baselines')) + ('dtllm.tasks.gsm',"
            "'dtllm.tasks.salbp'))]; print(bad); sys.exit(1 if bad else 0)")
    run = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
