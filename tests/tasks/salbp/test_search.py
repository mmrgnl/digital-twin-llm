"""Простые методы B: декодеры, бюджет K, детерминизм, настройка (на малых данных)."""

import random

import pytest

from dtllm.tasks.salbp.canon.load import Instance
from dtllm.tasks.salbp.model.evaluate import evaluate
from dtllm.tasks.salbp.search import METHOD_NAMES, BudgetedEvaluator, BudgetExhausted, run_method
from dtllm.tasks.salbp.search.budgeted import compact
from dtllm.tasks.salbp.search.decode import KEYS, decode, key_vector, rule_solution

TOY = Instance("toy", "s", "toy", 10, (6, 4, 5, 5), ((1, 3), (2, 3), (3, 4)))  # оптимум 2


def random_instance(seed: int, n: int = 25) -> Instance:
    rng = random.Random(seed)
    times = tuple(rng.randint(1, 9) for _ in range(n))
    edges = tuple((i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1) if rng.random() < 0.08)
    return Instance(f"r{seed}", "s", "r", 10, times, edges)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("orientation", ["station", "task"])
def test_decoders_always_feasible(seed, orientation):
    inst = random_instance(seed)
    for key in KEYS:
        a = rule_solution(inst, key, orientation)
        ev = evaluate(inst, a)
        assert ev.feasible, (key, orientation, ev.violations[:2])
    rng = random.Random(seed)
    for _ in range(10):
        prio = [rng.random() for _ in range(inst.n)]
        for backward in (False, True):
            assert evaluate(inst, decode(inst, prio, orientation, backward)).feasible


def test_keys_and_unknown():
    assert key_vector(TOY, "positional_weight") == [6 + 5 + 5, 4 + 5 + 5, 10, 5]
    assert key_vector(TOY, "longest_time") == [6, 4, 5, 5]
    with pytest.raises(ValueError):
        key_vector(TOY, "nope")
    with pytest.raises(ValueError):
        decode(TOY, [1, 1, 1, 1], "bogus")


def test_compact_removes_empty_stations():
    assert compact({1: 1, 2: 4, 3: 4, 4: 9}) == {1: 1, 2: 2, 3: 2, 4: 3}


def test_budgeted_evaluator_counts_and_caches():
    ev = BudgetedEvaluator(TOY, 2)
    a = {1: 1, 2: 1, 3: 2, 4: 2}
    assert ev.evaluate(a).n_stations == 2
    assert ev.evaluate({1: 1, 2: 1, 3: 5, 4: 5}).n_stations == 2  # то же решение после сжатия: кэш
    assert (ev.used, ev.cache_hits) == (1, 1)
    ev.evaluate({1: 1, 2: 2, 3: 3, 4: 4})
    with pytest.raises(BudgetExhausted):
        ev.evaluate({1: 1, 2: 1, 3: 2, 4: 3})
    assert ev.best_stations == 2 and ev.best_assignment == a
    with pytest.raises(ValueError):
        BudgetedEvaluator(TOY, 0)


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_methods_respect_budget_and_are_deterministic(method, medium_inst):
    r1 = run_method(medium_inst, method, 30, seed=3)
    r2 = run_method(medium_inst, method, 30, seed=3)
    assert r1.evaluations <= 30 and r1.best_stations is not None
    assert (r1.best_stations, r1.best_assignment, r1.history) == (r2.best_stations, r2.best_assignment, r2.history)
    assert evaluate(medium_inst, r1.best_assignment).n_stations == r1.best_stations
    assert len(r1.history) == r1.evaluations and r1.history == sorted(r1.history, reverse=True)
    assert r1.best_stations <= medium_inst.n


def test_priority_rules_finds_toy_optimum():
    r = run_method(TOY, "priority_rules", 10)
    assert r.best_stations == 2 and r.evaluations <= 10


def test_random_methods_depend_on_seed_and_improve_with_budget(medium_inst):
    small = run_method(medium_inst, "random_priority", 5, seed=1, params={"noise": 1.0})
    large = run_method(medium_inst, "random_priority", 200, seed=1, params={"noise": 1.0})
    assert large.best_stations <= small.best_stations
    a = run_method(medium_inst, "local_search", 60, seed=1, params={"start": "common"})
    b = run_method(medium_inst, "local_search", 60, seed=2, params={"start": "common"})
    assert a.seed == 1 and b.seed == 2
    assert run_method(medium_inst, "priority_rules", 20).seed is None


def test_local_search_improves_common_start(medium_inst):
    r = run_method(medium_inst, "local_search", 400, seed=0, params={"start": "common"})
    assert r.best_stations < medium_inst.n  # из общего старта (m = n) спуск что-то находит
    assert r.history[0] == medium_inst.n


def test_unknown_method_and_params(medium_inst):
    with pytest.raises(ValueError):
        run_method(medium_inst, "nope", 5)
    with pytest.raises(ValueError):
        run_method(medium_inst, "priority_rules", 5, params={"bogus": 1})


def test_tune_aggregate_and_selection():
    from dtllm.tasks.salbp.baselines_tune import aggregate, select_best

    rows = []
    for method, cfg, succ in (("a", "a:x=1", 1), ("a", "a:x=2", 0), ("b", "b:-", 1)):
        for cl in ("c1", "c2"):
            for unit in (cl, cl + "_copy"):
                rows.append({"method": method, "config": cfg, "K": 20, "cluster": cl, "unit": unit, "success": succ,
                             "gap": 0 if succ else 1, "m_star": 5, "seconds": 0.1})
    summ = aggregate(rows, ("method", "config", "K"))
    best = select_best(summ)
    assert best[("a", 20)]["config"] == "a:x=1" and best[("a", 20)]["success"] == 1.0
    assert best[("b", 20)]["clusters"] == 2
    # кластер усредняется отдельно: оригинал и копия одного кластера не дают двойного веса
    rows.append({"method": "a", "config": "a:x=1", "K": 20, "cluster": "c1", "unit": "c1_x", "success": 0, "gap": 1,
                 "m_star": 5, "seconds": 0.1})
    a1 = [r for r in aggregate(rows, ("method", "config", "K")) if r["config"] == "a:x=1"][0]
    assert a1["success"] == pytest.approx((2 / 3 + 1) / 2, abs=1e-3)
