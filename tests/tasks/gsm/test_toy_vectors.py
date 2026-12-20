"""Ручные тест-векторы коллег (учебная цепь, ромб, клиентские пределы) на оценщике dtllm.

Расхождение семантики: у коллег `max_net_lead_time` задавался только у архивных цепей, у нас
скрытая граница `tau_j <= max_time_j - T_j` (модель `moncayo`) действует у всех стадий с
предшественниками. Поэтому план «задержки» коллег (стоимость 3*sqrt(5)) допустим в модели
`corrected` и нарушает ровно скрытую границу в модели `moncayo`.
"""

import math
from itertools import product

import pytest

from dtllm.tasks.gsm.exact.milp import solve
from dtllm.tasks.gsm.model.derived import compute_derived
from dtllm.tasks.gsm.model.evaluate import evaluate

from .toy import diamond, fork, net_limit_chain, sol, warehouse_shop

START = sol(warehouse=(0, 0), shop=(0, 0))
DELAYED = sol(warehouse=(0, 4), shop=(4, 0))
INVALID = sol(warehouse=(0, 4), shop=(0, 0))


def kinds(result):
    return [(v["constraint"], v.get("stage") or tuple(v.get("arc"))) for v in result.violations]


@pytest.mark.parametrize("model,agg", [("moncayo", "moncayo"), ("corrected", "topological")])
def test_toy_coefficients_match_colleagues(model, agg):
    d = compute_derived(warehouse_shop(), agg)
    assert d.coef["warehouse"] == pytest.approx(1.0)
    assert d.coef["shop"] == pytest.approx(3.0)
    assert d.max_time == {"warehouse": 4.0, "shop": 5.0}


@pytest.mark.parametrize("model", ["moncayo", "corrected"])
def test_toy_start_cost_5_and_invalid_arc(model):
    chain = warehouse_shop()
    r = evaluate(chain, START, model)
    assert r.feasible and r.cost == pytest.approx(5.0)
    bad = evaluate(chain, INVALID, model)
    assert not bad.feasible
    assert kinds(bad) == [("arc", ("warehouse", "shop"))]


def test_toy_delayed_plan_differs_between_models():
    chain = warehouse_shop()
    ok = evaluate(chain, DELAYED, "corrected")
    assert ok.feasible and ok.cost == pytest.approx(3 * math.sqrt(5))
    hidden = evaluate(chain, DELAYED, "moncayo")
    assert not hidden.feasible
    assert kinds(hidden) == [("hidden_bound", "shop")]
    assert hidden.violations[0]["amount"] == pytest.approx(1.0)


def test_toy_exhaustive_both_models():
    chain = warehouse_shop()
    for model, max_incoming in (("corrected", 4), ("moncayo", 3)):
        expected = {
            (out, inc): math.sqrt(4 - out) + 3 * math.sqrt(1 + inc)
            for inc in range(max_incoming + 1) for out in range(inc + 1)
        }
        actual = {}
        for out, inc in product(range(5), repeat=2):
            r = evaluate(chain, sol(warehouse=(0, out), shop=(inc, 0)), model)
            assert r.feasible == ((out, inc) in expected), (model, out, inc)
            if r.feasible:
                assert r.cost == pytest.approx(expected[out, inc])
                actual[out, inc] = r.cost
        assert len(actual) == (15 if model == "corrected" else 10)
        assert min(actual.values()) == pytest.approx(5.0)


@pytest.mark.parametrize("model", ["moncayo", "corrected"])
def test_toy_exact_solver_confirms_optimum_5(model):
    result = solve(warehouse_shop(), model, time_limit=30)
    assert result.status == "OPTIMAL"
    assert result.cost == pytest.approx(5.0)


@pytest.mark.parametrize("model", ["moncayo", "corrected"])
def test_toy_basic_violations(model):
    chain = warehouse_shop()
    cases = (
        (sol(other=(0, 0)), "unknown_stage"),
        ({"S": {"warehouse": 0}, "SI": {}}, "missing_stage"),
        ({"S": {"warehouse": 0, "shop": 0.5}, "SI": {"shop": 0}}, "integrality"),
        (sol(warehouse=(1, 0), shop=(0, 0)), "bounds_SI"),  # у источника SI должен быть 0
        (sol(warehouse=(0, 0), shop=(0, 2)), "service_time"),  # клиентский предел S <= 0
    )
    for solution, constraint in cases:
        r = evaluate(chain, solution, model)
        assert not r.feasible
        assert constraint in {v["constraint"] for v in r.violations}, (constraint, r.violations)


def test_fork_with_two_customer_limits():
    chain = fork()
    for model in ("moncayo", "corrected"):
        d = compute_derived(chain, "moncayo" if model == "moncayo" else "topological")
        assert d.coef["warehouse"] == pytest.approx(0.2 * math.sqrt(18))
        assert d.coef["shop_a"] == pytest.approx(1.8)
        assert d.coef["shop_b"] == pytest.approx(2.4)
        plan = sol(warehouse=(0, 1), shop_a=(1, 0), shop_b=(1, 4))
        r = evaluate(chain, plan, model)
        # tau: warehouse=1, shop_a=2, shop_b=0
        assert r.feasible
        assert r.cost == pytest.approx(d.coef["warehouse"] + d.coef["shop_a"] * math.sqrt(2))
        plan["S"]["shop_a"] = 1  # клиентский предел shop_a равен 0
        bad = evaluate(chain, plan, model)
        assert kinds(bad) == [("service_time", "shop_a")]


def test_diamond_accumulation_is_independent_of_row_order():
    chain = diamond()  # строки идут в порядке D, B, C, A
    expected = {"A": 0.2 * math.sqrt(18), "B": 1.8, "C": 2.4, "D": 6.6}
    for agg in ("moncayo", "topological"):
        d = compute_derived(chain, agg)
        assert d.z == pytest.approx(1.0)
        assert d.max_time == {"D": 7.0, "B": 6.0, "C": 5.0, "A": 4.0}
        for k, v in expected.items():
            assert d.coef[k] == pytest.approx(v), (agg, k)
    plan = sol(A=(0, 0), B=(0, 2), C=(0, 0), D=(2, 0))
    for model in ("moncayo", "corrected"):
        r = evaluate(chain, plan, model)
        assert r.cost == pytest.approx(2 * expected["A"] + expected["C"] + math.sqrt(3) * expected["D"])
        broken = sol(A=(0, 0), B=(0, 2), C=(0, 0), D=(1, 0))
        assert kinds(evaluate(chain, broken, model)) == [("arc", ("B", "D"))]


def test_archive_net_limit_is_distinct_from_nonnegativity():
    chain = net_limit_chain()
    plan = sol(A=(0, 0), B=(0, 0))
    r = evaluate(chain, plan, "moncayo")
    assert kinds(r) == [("hidden_bound", "B")]  # tau_B = 2 > 3 - 2
    assert evaluate(chain, plan, "corrected").feasible
