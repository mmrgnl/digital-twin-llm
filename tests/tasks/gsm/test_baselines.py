import math

import pytest

from dtllm.tasks.gsm.baselines import METHODS, common_start, local_search
from dtllm.tasks.gsm.canon.load import load_chain
from dtllm.tasks.gsm.model.evaluate import evaluate

from .toy import SL_Z1, stage, toy_chain, warehouse_shop

MODELS = ("moncayo", "corrected")


def test_zero_start_on_toy():
    chain = warehouse_shop()
    start = common_start(chain, "corrected")
    assert all(v == 0 for d in start.values() for v in d.values())
    assert evaluate(chain, start, "corrected").cost == pytest.approx(5.0)


def test_repair_respects_hidden_bound_and_propagates_along_arc():
    # B (T=2) после A (T=1): нулевой план нарушает скрытую границу tau_B <= max_time_B - T_B = 1,
    # ремонт поднимает S_B до 1, а SI клиента C до 1.
    chain = toy_chain("toy_repair", [
        stage("A", 1, 2, cost=1.0),
        stage("B", 2, 1, cost=1.0),
        stage("C", 0, 0, cost=0.0, std=5.0, sl=SL_Z1, mst=0),
    ], [("A", "B"), ("B", "C")])
    start = common_start(chain, "moncayo")
    assert evaluate(chain, start, "moncayo").feasible
    assert (start["S"]["B"], start["SI"]["C"]) == (1, 1)
    assert common_start(chain, "corrected")["S"]["B"] == 0


@pytest.mark.parametrize("model", MODELS)
def test_budget_is_never_exceeded_and_search_never_worsens_start(model):
    chain = warehouse_shop()
    start = common_start(chain, model)
    for method in METHODS:
        for k in (5, 200):
            r = local_search(chain, start, method, k, model=model)
            assert r.evaluations <= k and r.budget == k
            assert r.best_cost <= r.start_cost
            assert evaluate(chain, {"S": {i: t["s"] for i, t in r.best_solution.items()},
                                    "SI": {i: t["si"] for i, t in r.best_solution.items()}}, model).feasible


def test_block_move_crosses_cut_where_single_move_is_stuck():
    chain = toy_chain("toy_cut", [
        stage("A", 1, 1, cost=100.0),
        stage("B", 1, 0, cost=0.0, std=5.0, sl=SL_Z1, mst=0),
    ], [("A", "B")])
    # coef_A = 0.2*100*5 = 100, coef_B = 0.2*100*5 = 100 (cum_cost_B = 0 + 100)
    start = common_start(chain, "corrected")
    assert evaluate(chain, start, "corrected").cost == pytest.approx(200.0)
    single = local_search(chain, start, "single", 200, model="corrected")
    block = local_search(chain, start, "block", 200, model="corrected")
    # один ход сдвигает S_A и SI_B вместе: tau_A 1 -> 0, tau_B 1 -> 2
    assert block.best_cost == pytest.approx(100 * math.sqrt(2))
    assert single.best_cost == pytest.approx(200.0)


def test_random_block_is_deterministic_given_seed():
    chain = load_chain("07")
    start = common_start(chain, "corrected")
    a = local_search(chain, start, "random_block", 60, model="corrected", seed=11)
    b = local_search(chain, start, "random_block", 60, model="corrected", seed=11)
    c = local_search(chain, start, "random_block", 60, model="corrected", seed=12)
    assert (a.best_cost, a.evaluations, a.best_solution) == (b.best_cost, b.evaluations, b.best_solution)
    assert a.seed == 11 and c.seed == 12


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("chain_id", ["01", "07"])
def test_three_methods_run_with_equal_budget_on_real_chains(chain_id, model):
    chain = load_chain(chain_id)
    start = common_start(chain, model)
    k = 40
    results = {m: local_search(chain, start, m, k, model=model) for m in METHODS}
    assert {r.budget for r in results.values()} == {k}
    assert all(r.evaluations <= k and r.best_cost <= r.start_cost for r in results.values())
    assert len({r.start_cost for r in results.values()}) == 1  # общий старт


def test_common_start_is_feasible_on_all_chains_in_both_models():
    from dtllm.tasks.gsm.canon.load import load_all
    for cid, chain in load_all().items():
        for model in MODELS:
            assert evaluate(chain, common_start(chain, model), model).feasible, (cid, model)


def test_bad_arguments():
    chain = warehouse_shop()
    start = common_start(chain, "corrected")
    with pytest.raises(ValueError):
        local_search(chain, start, "single", 0, model="corrected")
    with pytest.raises(ValueError):
        local_search(chain, start, "nope", 5, model="corrected")
    with pytest.raises(ValueError):
        local_search(chain, start, "single", 5, model="x")
