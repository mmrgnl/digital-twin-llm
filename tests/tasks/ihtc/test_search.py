"""Простые методы C: бюджет K, общий старт, детерминизм, бесплатная проверка допустимости."""

from random import Random

import pytest

from dtllm.tasks.ihtc.model import Instance, Solution, evaluate
from dtllm.tasks.ihtc.model.greedy import assign_nurses
from dtllm.tasks.ihtc.model.nursing import evaluate_plan
from dtllm.tasks.ihtc.model.start import start_plan
from dtllm.tasks.ihtc.search import GRIDS, METHOD_NAMES, BudgetedEvaluator, BudgetExhausted, run_method
from dtllm.tasks.ihtc.search.plans import MOVES, free_slots, move, random_plan, violates
from dtllm.tasks.ihtc.split.select import generate_data

from .conftest import make_data, patient


@pytest.fixture(scope="module")
def toy():
    return Instance(make_data([patient("p0", mandatory=True), patient("p1", gender="B"), patient("p2")]))


@pytest.fixture(scope="module")
def generated():
    """Свежие задачи на 10 и 14 пациентов (2 палаты: расстановка медсестёр быстрая)."""
    return [Instance(generate_data(seed, cell)) for seed, cell in ((11, (10, 7, 2)), (12, (14, 7, 2)))]


def _feasible(instance, plan):
    return evaluate(instance, Solution(plan, assign_nurses(instance, plan))).feasible


def test_free_check_matches_evaluator(toy, generated):
    rng = Random(0)
    for instance in (toy, *generated):
        seen = set()
        for _ in range(400):
            plan = {p: (rng.randrange(instance.days), rng.randrange(len(instance.room_ids)),
                        rng.randrange(len(instance.theater_ids)))
                    for p in range(len(instance.patients)) if rng.random() < 0.6}
            seen.add(not violates(instance, plan))
            assert violates(instance, plan) != _feasible(instance, plan)
        for _ in range(100):  # и на допустимых
            plan = random_plan(instance, rng, 0.4)
            if plan is not None:
                assert not violates(instance, plan) and _feasible(instance, plan)


def test_free_slots_and_moves_stay_feasible(generated):
    instance, rng = generated[0], Random(1)
    plan = start_plan(instance)
    for p in range(len(instance.patients)):
        slots = free_slots(instance, plan, p)
        assert all(not violates(instance, {**plan, p: s}) for s in slots)
    for kind in MOVES:
        for _ in range(50):
            out = move(instance, plan, rng, kind)
            assert out is None or not violates(instance, out)
    with pytest.raises(ValueError):
        move(instance, plan, rng, "bogus")


def test_budget_is_strict_and_start_is_free(toy):
    start = start_plan(toy)
    calls = []

    def evaluator(instance, plan):
        calls.append(plan)
        return evaluate_plan(instance, plan)

    ev = BudgetedEvaluator(toy, 2, start, evaluator=evaluator)
    assert ev.used == 0 and len(calls) == 1 and ev.best_cost == ev.start_cost
    ev.evaluate(start)  # повтор старта бесплатен
    assert ev.used == 0
    plans = []
    rng = Random(0)
    while len(plans) < 3:
        plan = random_plan(toy, rng, 0.3)
        if plan != start and plan not in plans:
            plans.append(plan)
    ev.evaluate(plans[0])
    ev.evaluate(plans[0])
    ev.evaluate(plans[1])
    assert ev.used == 2 and len(ev.history) == 2
    with pytest.raises(BudgetExhausted):
        ev.evaluate(plans[2])
    assert len(calls) == 3
    with pytest.raises(ValueError):
        BudgetedEvaluator(toy, 0, start)


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_methods_budget_determinism_not_worse_than_start(method, toy, generated):
    for instance in (toy, *generated):
        calls = []
        for params in (GRIDS[method][0], GRIDS[method][-1]):
            a = run_method(instance, method, 30, seed=3, params=params)
            b = run_method(instance, method, 30, seed=3, params=params, cache={})
            assert (a.best_cost, a.best_plan, a.history, a.evaluations) == (
                b.best_cost, b.best_plan, b.history, b.evaluations)
            assert a.evaluations <= 30 and len(a.history) == a.evaluations
            assert a.best_cost <= a.start_cost and a.history == sorted(a.history, reverse=True)
            check = evaluate_plan(instance, a.best_plan).evaluation
            assert check.feasible and check.total_cost == a.best_cost
            calls.append(a.evaluations)
        assert max(calls) > 0


def test_shared_cache_does_not_change_budget(generated):
    instance, cache = generated[0], {}
    first = run_method(instance, "random_search", 10, seed=1, cache=cache)
    again = run_method(instance, "random_search", 10, seed=1, cache=cache)
    assert first.evaluations == again.evaluations == 10 and first.history == again.history


def test_grids_are_small_and_unknown_method(toy):
    assert set(GRIDS) == set(METHOD_NAMES) and all(1 <= len(g) <= 6 for g in GRIDS.values())
    with pytest.raises(ValueError):
        run_method(toy, "nope")
