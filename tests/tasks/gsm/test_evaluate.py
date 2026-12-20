"""Тесты оценщика на синтетической цепи и на реальной цепи 07."""

import copy
import math

import pytest
from scipy.stats import norm

from dtllm.tasks.gsm.canon.load import Chain, Stage, load_chain
from dtllm.tasks.gsm.model.evaluate import evaluate, trivial_solution
from dtllm.tasks.gsm.paths import DATA_A_DIR


def _stage(i, t, depth, std=0.0, sl=0.0, mst=0.0):
    return Stage(id=i, stage_time=t, stage_cost=1.0, avg_demand=0.0, std_dev_demand=std,
                 service_level=sl, max_service_time=mst, rel_depth=depth, stage_time_std=None)


@pytest.fixture(scope="module")
def syn():
    """A(источник, T=2) -> B(T=3) -> C(сток, T=4); D(источник, T=1) -> C.
    max_time: A=2, B=5, D=1, C=9. cum_cost: A=1, B=2, D=1, C=4; cum_std = 2 у всех."""
    stages = (_stage("A", 2, 3, std=0), _stage("B", 3, 2), _stage("C", 4, 1, std=2.0, sl=0.95, mst=5),
              _stage("D", 1, 2))
    arcs = (("A", "B"), ("B", "C"), ("D", "C"))
    return Chain("syn", {}, {}, stages, arcs)


GOOD = {"S": {"A": 1, "B": 4, "C": 5, "D": 1}, "SI": {"A": 0, "B": 1, "C": 4, "D": 0}}
Z = norm.ppf(0.95)
GOOD_COST = 0.2 * Z * (1 * 2 * math.sqrt(1) + 4 * 2 * math.sqrt(3))  # tau: A=1, B=0, C=3, D=0


def kinds(res):
    return {v["constraint"] for v in res.violations}


@pytest.mark.parametrize("model", ["moncayo", "corrected"])
def test_syn_known_cost(syn, model):
    r = evaluate(syn, GOOD, model)
    assert r.feasible and r.violations == []
    assert r.tau == {"A": 1, "B": 0, "C": 3, "D": 0}
    assert r.cost == pytest.approx(GOOD_COST, rel=1e-12)


def mod(**ch):
    sol = copy.deepcopy(GOOD)
    for key, val in ch.items():
        var, st = key.split("_")
        sol[var][st] = val
    return sol


def test_integrality(syn):
    r = evaluate(syn, mod(SI_B=1.5), "corrected")
    assert "integrality" in kinds(r) and not r.feasible
    v = [v for v in r.violations if v["constraint"] == "integrality"][0]
    assert v["stage"] == "B" and v["amount"] == pytest.approx(0.5)


def test_bounds_S(syn):
    assert "bounds_S" in kinds(evaluate(syn, mod(S_C=10), "corrected"))
    assert "bounds_S" in kinds(evaluate(syn, mod(S_A=-1), "corrected"))


def test_bounds_SI(syn):
    assert "bounds_SI" in kinds(evaluate(syn, mod(SI_C=6), "corrected"))
    assert "bounds_SI" in kinds(evaluate(syn, mod(SI_A=1), "corrected"))  # у источника SI должен быть 0


def test_source_si_may_be_absent(syn):
    sol = copy.deepcopy(GOOD)
    del sol["SI"]["A"], sol["SI"]["D"]
    assert evaluate(syn, sol, "moncayo").feasible


def test_tau_nonneg_and_cost_none(syn):
    r = evaluate(syn, mod(S_A=3), "corrected")  # tau_A = 0 + 2 - 3 < 0
    assert "tau_nonneg" in kinds(r) and r.cost is None


def test_arc(syn):
    r = evaluate(syn, mod(SI_B=0, S_B=3), "corrected")  # S_A=1 > SI_B=0
    assert kinds(r) == {"arc"}
    assert r.violations[0]["arc"] == ["A", "B"] and r.violations[0]["amount"] == 1
    assert r.cost is not None  # стоимость считается и для недопустимого решения


def test_service_time(syn):
    r = evaluate(syn, mod(S_C=6), "corrected")
    assert kinds(r) == {"service_time"}


def test_hidden_bound_only_in_moncayo(syn):
    sol = mod(S_C=0, SI_C=5)  # tau_C = 9 > max_time_C - T_C = 5
    rm, rc = evaluate(syn, sol, "moncayo"), evaluate(syn, sol, "corrected")
    assert kinds(rm) == {"hidden_bound"} and rm.violations[0]["amount"] == pytest.approx(4)
    assert rc.feasible


def test_missing_and_unknown(syn):
    sol = copy.deepcopy(GOOD)
    del sol["S"]["B"], sol["SI"]["C"]
    sol["S"]["Z"] = 0
    r = evaluate(syn, sol, "moncayo")
    assert {"missing_stage", "unknown_stage"} <= kinds(r)
    assert r.cost is None
    miss = {(v["stage"], v["var"]) for v in r.violations if v["constraint"] == "missing_stage"}
    assert miss == {("B", "S"), ("C", "SI")}


def test_unknown_model(syn):
    with pytest.raises(ValueError):
        evaluate(syn, GOOD, "x")


def test_trivial_solution(syn):
    sol = trivial_solution(syn)
    assert sol["S"] == {s.id: 0 for s in syn.stages} == sol["SI"]
    r = evaluate(syn, sol, "corrected")
    assert r.feasible  # tau = T везде, S=0 допустимо
    assert r.cost == pytest.approx(0.2 * Z * (1 * 2 * math.sqrt(2) + 2 * 2 * math.sqrt(3) + 4 * 2 * math.sqrt(4) + 1 * 2 * 1))
    rm = evaluate(syn, sol, "moncayo")  # tau_B = 3 > max_time_B - T_B = 2: скрытая граница
    assert kinds(rm) == {"hidden_bound"} and rm.violations[0]["stage"] == "B"


def test_properties(syn):
    # монотонность по tau: уменьшение S_C при фиксированном SI увеличивает tau и стоимость
    costs = [evaluate(syn, mod(S_C=s), "corrected").cost for s in (5, 4, 3, 2)]
    assert costs == sorted(costs) and len(set(costs)) == 4
    assert evaluate(syn, GOOD, "moncayo").to_dict() == evaluate(syn, GOOD, "moncayo").to_dict()
    for bad in (mod(S_A=3), mod(S_C=6), mod(SI_B=1.5), mod(SI_C=6)):
        assert evaluate(syn, bad, "moncayo").violations


# ---- реальная цепь 07 ----

pytestmark_data = pytest.mark.skipif(not DATA_A_DIR.exists(), reason="нет данных data/ семейства A")


@pytest.fixture(scope="module")
def chain07():
    return load_chain("07")


@pytest.fixture(scope="module")
def moncayo07():
    from dtllm.tasks.gsm.reference.moncayo import build_snapshot
    return build_snapshot(7, "10min")


@pytestmark_data
def test_chain07_moncayo_solution_feasible(chain07, moncayo07):
    sol = {"S": moncayo07["S"], "SI": moncayo07["SI"]}
    assert evaluate(chain07, sol, "moncayo").feasible
    assert evaluate(chain07, sol, "corrected").feasible


@pytestmark_data
def test_chain07_tau_over_cap_violates_only_hidden_bound(chain07, moncayo07):
    from dtllm.tasks.gsm.model.derived import compute_derived
    d = compute_derived(chain07, "moncayo")
    preds = {s.id: chain07.predecessors(s.id) for s in chain07.stages}
    j = next(s.id for s in chain07.stages if preds[s.id] and s.stage_time >= 1)
    sol = {"S": dict(moncayo07["S"]), "SI": dict(moncayo07["SI"])}
    sol["SI"][j] = math.floor(d.max_time[j] - chain07.stage(j).stage_time + 1e-9)
    sol["S"][j] = 0
    rm = evaluate(chain07, sol, "moncayo")
    assert {v["constraint"] for v in rm.violations} == {"hidden_bound"}
    assert rm.violations[0]["stage"] == j
    assert evaluate(chain07, sol, "corrected").feasible
