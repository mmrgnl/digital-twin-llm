"""Простые методы (этап 6а): единый интерфейс, бюджет, детерминизм, допустимость, ремонт."""

import json
import random

import pytest

from dtllm.tasks.gsm.baselines import common_start
from dtllm.tasks.gsm.canon.load import load_chain
from dtllm.tasks.gsm.model.evaluate import evaluate
from dtllm.tasks.gsm.paths import DERIVED_DIR
from dtllm.tasks.gsm.search import METHOD_NAMES, PARAMS, PRIVILEGED, STOCHASTIC, repair, run_method
from dtllm.tasks.gsm.search.params import MethodParams

from .toy import SL_Z1, diamond, fork, net_limit_chain, stage, toy_chain, warehouse_shop

MODELS = ("moncayo", "corrected")
REF = DERIVED_DIR / "reference" / "A"
needs_ref = pytest.mark.skipif(not (REF / "exact").exists(), reason="нет derived/reference")


def sink_cap_chain():
    # у стока предел S = 0 и скрытая граница требует S >= 1, если SI велик: ремонт должен опустить предков
    return toy_chain("toy_cap", [
        stage("A", 3, 3, cost=1.0),
        stage("B", 2, 2, cost=1.0),
        stage("C", 1, 0, cost=1.0, std=4.0, sl=SL_Z1, mst=0),
    ], [("A", "B"), ("B", "C")])


CHAINS = [warehouse_shop, fork, diamond, net_limit_chain, sink_cap_chain]


def exact_cost(chain, model):
    """Перебор целых решений для крошечных цепей (проверка оптимальности на синтетике)."""
    from itertools import product

    from dtllm.tasks.gsm.search.structure import structure

    st = structure(chain, model)
    best = None
    ranges_s = [range(0, st.s_cap(j) + 1) for j in range(st.n)]
    ranges_si = [range(0, 1) if st.is_source[j] else range(0, st.ub_si[j] + 1) for j in range(st.n)]
    for S in product(*ranges_s):
        for SI in product(*ranges_si):
            sol = {"S": dict(zip(st.ids, S, strict=True)), "SI": dict(zip(st.ids, SI, strict=True))}
            r = evaluate(chain, sol, model)
            if r.feasible and (best is None or r.cost < best):
                best = r.cost
    return best


def feasible_chain(make, model):
    chain = make()
    try:
        common_start(chain, model)
    except ValueError:
        pytest.skip("синтетическая цепь недопустима в этой модели")
    return chain


@pytest.mark.parametrize("make", CHAINS)
@pytest.mark.parametrize("model", MODELS)
def test_repair_gives_feasible_for_random_garbage(make, model):
    chain = feasible_chain(make, model)
    rng = random.Random(7)
    ids = [s.id for s in chain.stages]
    for _ in range(60):
        garbage = {"S": {i: rng.randint(-5, 30) for i in ids}, "SI": {i: rng.randint(-5, 30) for i in ids}}
        fixed = repair(chain, garbage, model)
        assert evaluate(chain, fixed, model).feasible
    # допустимое решение ремонт не меняет
    start = common_start(chain, model)
    assert repair(chain, start, model) == start
    # пропуски и нецелые значения тоже чинятся
    assert evaluate(chain, repair(chain, {"S": {ids[0]: 2.6}, "SI": {}}, model), model).feasible


def test_repair_real_chains_feasible_both_models():
    rng = random.Random(1)
    for cid in ("01", "02", "05"):
        chain = load_chain(cid)
        ids = [s.id for s in chain.stages]
        for model in MODELS:
            for _ in range(10):
                g = {"S": {i: rng.randint(0, 60) for i in ids}, "SI": {i: rng.randint(0, 60) for i in ids}}
                assert evaluate(chain, repair(chain, g, model), model).feasible


@pytest.mark.parametrize("make", CHAINS)
@pytest.mark.parametrize("model", MODELS)
def test_all_methods_budget_determinism_feasibility_on_synthetic(make, model):
    chain = feasible_chain(make, model)
    warm = common_start(chain, model)
    for method in METHOD_NAMES:
        for k in (1, 7, 40):
            a = run_method(chain, method, k, model=model, seed=3, warm=warm)
            b = run_method(chain, method, k, model=model, seed=3, warm=warm)
            assert a.evaluations <= k and a.budget == k
            assert (a.best_cost, a.history, a.best_solution) == (b.best_cost, b.history, b.best_solution)
            assert len(a.history) == a.evaluations
            if a.best_solution is not None:
                r = evaluate(chain, a.best_solution, model)
                assert r.feasible and r.cost == pytest.approx(a.best_cost)
            costs = [c for c in a.history if c is not None]
            assert costs == sorted(costs, reverse=True)  # лучшая стоимость не растёт
            assert a.version == PARAMS[method].version and a.params == PARAMS[method]().to_dict()


def test_start_evaluation_costs_budget_and_k1_returns_start():
    chain = warehouse_shop()
    r = run_method(chain, "random_search", 1, model="corrected")
    assert r.evaluations == 1
    assert r.best_cost == pytest.approx(evaluate(chain, common_start(chain, "corrected"), "corrected").cost)


def test_methods_find_optimum_on_tiny_synthetic_chain():
    chain = warehouse_shop()
    for model in MODELS:
        opt = exact_cost(chain, model)
        got = {m: run_method(chain, m, 200, model=model, seed=0, warm=common_start(chain, model)).best_cost
               for m in ("coordinate_descent", "random_search", "simulated_annealing", "relaxation_round", "block")}
        assert got["coordinate_descent"] == pytest.approx(opt)
        assert got["relaxation_round"] == pytest.approx(opt)
        assert all(v >= opt - 1e-9 for v in got.values())


def test_seed_changes_stochastic_methods_only():
    chain = load_chain("05")
    for method in sorted(STOCHASTIC - {"relaxation_round"}):
        costs = {run_method(chain, method, 60, seed=s, params={"n_starts": 2} if method == "coordinate_descent" else None).best_cost
                 for s in range(4)}
        assert len(costs) > 1, method
    for method in ("single", "block", "simple_rules"):
        assert run_method(chain, method, 60, seed=0).best_cost == run_method(chain, method, 60, seed=9).best_cost


def test_simple_rules_describe_rules():
    chain = warehouse_shop()  # warehouse T=4 -> shop T=1, предел S у магазина 0
    r = run_method(chain, "simple_rules", 5, model="corrected")
    assert r.evaluations == 2  # правило zero и правило sinks_only
    from dtllm.tasks.gsm.search.methods import rule_sinks_only, rule_zero
    from dtllm.tasks.gsm.search.structure import structure

    st = structure(chain, "corrected")
    S0, SI0 = rule_zero(st)
    assert S0 == [0, 0] and SI0 == [0, 0]
    S1, SI1 = rule_sinks_only(st)
    # у склада tau = 0 (S = SI + T = 4), у магазина S = клиентский предел 0, SI = 4
    assert (S1, SI1) == ([4, 0], [0, 4])


def test_params_versioned_and_validated():
    for name, cls in PARAMS.items():
        assert issubclass(cls, MethodParams) and cls.version
        assert cls.from_dict(cls().to_dict()) == cls()
    with pytest.raises(ValueError):
        run_method(warehouse_shop(), "random_search", 5, params={"bogus": 1})
    with pytest.raises(ValueError):
        run_method(warehouse_shop(), "no_such_method", 5)
    with pytest.raises(ValueError):
        run_method(warehouse_shop(), "moncayo_polish", 5)  # нужен warm
    with pytest.raises(ValueError):
        run_method(warehouse_shop(), "single", 0)
    assert PRIVILEGED == {"moncayo_polish"}


@needs_ref
@pytest.mark.parametrize("cid", ["01", "02"])
@pytest.mark.parametrize("model", MODELS)
def test_methods_on_real_chains_01_02(cid, model):
    chain = load_chain(cid)
    exact = json.loads((REF / "exact" / model / f"chain_{cid}.json").read_text())["cost"]
    m35 = json.loads((REF / "moncayo" / "35min" / f"chain_{cid}.json").read_text())
    warm = {"S": m35["S"], "SI": m35["SI"]}
    for method in METHOD_NAMES:
        r = run_method(chain, method, 50, model=model, seed=0, warm=warm)
        assert r.evaluations <= 50
        assert r.best_cost is not None and r.best_cost >= exact * (1 - 1e-9)
        assert evaluate(chain, r.best_solution, model).feasible
    # релаксация + округление + ремонт находит оптимум на малых цепях
    rel = run_method(chain, "relaxation_round", 50, model=model, seed=0)
    assert rel.best_cost == pytest.approx(exact, rel=1e-6)
    assert rel.notes["starts_solved"] >= 2 and "whitebox_seconds" in rel.notes
    # шлифовка из решения Moncayo не хуже его
    pol = run_method(chain, "moncayo_polish", 50, model=model, warm=warm)
    assert pol.best_cost <= evaluate(chain, warm, model).cost + 1e-9


@needs_ref
def test_relaxation_solvers_agree_on_small_chain_and_stay_feasible():
    chain = load_chain("05")
    exact = json.loads((REF / "exact" / "moncayo" / "chain_05.json").read_text())["cost"]
    for solver in ("slsqp", "trust-constr", "slp"):
        r = run_method(chain, "relaxation_round", 40, params={"solver": solver, "n_starts": 3})
        assert r.best_cost is not None and exact <= r.best_cost <= exact * 1.25, solver


def test_repair_lowers_ancestors_when_sink_cap_unreachable():
    chain = sink_cap_chain()
    big = {"S": {"A": 3, "B": 5, "C": 0}, "SI": {"A": 0, "B": 3, "C": 5}}
    assert not evaluate(chain, big, "moncayo").feasible
    fixed = repair(chain, big, "moncayo")
    assert evaluate(chain, fixed, "moncayo").feasible
    assert fixed["S"]["B"] < 5  # S предка снижен, иначе у стока скрытая граница несовместима с клиентским пределом
