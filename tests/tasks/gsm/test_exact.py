"""Тесты точного MILP: сверка с полным перебором и ожидаемыми значениями."""

import itertools
import math
from dataclasses import replace

import pytest

from dtllm.tasks.gsm.canon.load import Chain, Stage, load_chain
from dtllm.tasks.gsm.exact.joint import solve_joint_lp, solve_tree_dp
from dtllm.tasks.gsm.exact.milp import solve
from dtllm.tasks.gsm.model.evaluate import evaluate


def _stage(i, T, cost, std, sl, mst, depth):
    return Stage(id=i, stage_time=T, stage_cost=cost, avg_demand=0.0, std_dev_demand=std,
                 service_level=sl, max_service_time=mst, rel_depth=depth, stage_time_std=None)


def synthetic() -> Chain:
    """P1 -> M -> R1, P2 -> M; M -> R2 (дробное время у P2)."""
    st = (_stage("P1", 2.0, 1.0, 0.0, 0.0, 0.0, 2), _stage("P2", 1.5, 1.2, 0.0, 0.0, 0.0, 2),
          _stage("M", 2.0, 2.0, 0.0, 0.0, 0.0, 1), _stage("R1", 1.0, 3.0, 4.0, 0.95, 2.0, 0),
          _stage("R2", 2.0, 3.5, 3.0, 0.95, 3.0, 0))
    arcs = (("P1", "M"), ("P2", "M"), ("M", "R1"), ("M", "R2"))
    return Chain("syn", {}, {}, st, arcs)


def brute(chain: Chain, model: str) -> float:
    from dtllm.tasks.gsm.model.derived import compute_derived
    from dtllm.tasks.gsm.model.evaluate import MODELS
    d = compute_derived(chain, MODELS[model])
    ids = [s.id for s in chain.stages]
    has_pred = {i: bool(chain.predecessors(i)) for i in ids}
    rng_s = [range(0, math.floor(d.max_time[i] + 1e-9) + 1) for i in ids]
    sis = [i for i in ids if has_pred[i]]
    rng_si = [range(0, math.floor(d.max_time[i] - chain.stage(i).stage_time + 1e-9) + 1) for i in sis]
    best = math.inf
    for sv in itertools.product(*rng_s):
        S = dict(zip(ids, sv))
        for siv in itertools.product(*rng_si):
            SI = {i: 0 for i in ids}
            SI.update(dict(zip(sis, siv)))
            ev = evaluate(chain, {"S": S, "SI": SI}, model, d)
            if ev.feasible and ev.cost < best:
                best = ev.cost
    return best


@pytest.mark.parametrize("model", ["moncayo", "corrected"])
def test_synthetic_matches_brute_force(model):
    chain = synthetic()
    r = solve(chain, model, time_limit=30)
    assert r.status == "OPTIMAL"
    assert r.cost == pytest.approx(brute(chain, model), rel=1e-9)
    ev = evaluate(chain, {"S": r.S, "SI": r.SI}, model)
    assert ev.feasible and ev.cost == pytest.approx(r.cost, rel=1e-9)


def test_chain01_and_07():
    c01, c07 = load_chain("01"), load_chain("07")
    r1 = solve(c01, "moncayo", 30)
    assert r1.status == "OPTIMAL" and r1.cost == pytest.approx(3965.4644566951597, rel=1e-9)
    res = {m: solve(c07, m, 30) for m in ("moncayo", "corrected")}
    assert all(r.status == "OPTIMAL" for r in res.values())
    assert res["moncayo"].cost == pytest.approx(2325076.9947021585, rel=1e-9)
    assert res["corrected"].cost == pytest.approx(2088240.78, rel=1e-8)
    assert res["corrected"].cost <= res["moncayo"].cost
    for m, r in res.items():
        ev = evaluate(c07, {"S": r.S, "SI": r.SI}, m)
        assert ev.feasible and ev.cost == pytest.approx(r.cost, rel=1e-9)


def test_not_attempted_over_threshold():
    r = solve(load_chain("07"), "corrected", 10, max_vars=10)
    assert r.status == "NOT_ATTEMPTED" and r.reason and r.cost is None


def test_warm_start_does_not_change_result():
    c = load_chain("07")
    import json
    from dtllm.tasks.gsm.paths import DERIVED_DIR
    p = DERIVED_DIR / "reference" / "A" / "moncayo" / "35min" / "chain_07.json"
    if not p.exists():
        pytest.skip("нет снимка Moncayo")
    d = json.loads(p.read_text())
    a = solve(c, "corrected", 30, warm_start={"S": d["S"], "SI": d["SI"]})
    b = solve(c, "corrected", 30)
    assert a.cost == pytest.approx(b.cost, rel=1e-9)


# LP по совместным распределениям и динамика по дереву (exact/joint.py)


@pytest.mark.parametrize("model", ["moncayo", "corrected"])
def test_joint_synthetic_matches_brute_force(model):
    chain = synthetic()
    expected = brute(chain, model)
    for res in (solve_joint_lp(chain, model), solve_tree_dp(chain, model)):
        assert res.status == "OPTIMAL"
        assert res.cost == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("model", ["moncayo", "corrected"])
def test_cycle_matches_brute_force(model):
    """Лишняя дуга P1 -> R1 создаёт цикл в неориентированном графе."""
    base = synthetic()
    chain = replace(base, arcs=base.arcs + (("P1", "R1"),))
    expected = brute(chain, model)
    assert solve_tree_dp(chain, model).cost == pytest.approx(expected, rel=1e-9)
    lp = solve_joint_lp(chain, model)
    assert lp.best_bound <= expected * (1 + 1e-9)


@pytest.mark.parametrize("model", ["moncayo", "corrected"])
@pytest.mark.parametrize("chain_id", ["03", "05", "07"])
def test_joint_matches_milp(chain_id, model):
    chain = load_chain(chain_id)
    ref = solve(chain, model, time_limit=60)
    assert ref.status == "OPTIMAL"
    lp = solve_joint_lp(chain, model)
    assert lp.status == "OPTIMAL" and lp.cost == pytest.approx(ref.cost, rel=1e-7)
    dp = solve_tree_dp(chain, model)
    assert dp.status in {"OPTIMAL", "NOT_ATTEMPTED"}
    if dp.status == "OPTIMAL":
        assert dp.cost == pytest.approx(ref.cost, rel=1e-7)


def test_joint_size_limit():
    assert solve_joint_lp(load_chain("07"), max_joint=10).status == "NOT_ATTEMPTED"
