"""Расстановка медсестёр программой: точность, достижимость полного оптимума, детерминированность."""

import itertools
import json

import pytest

from dtllm.tasks.ihtc.exact.cpsat import solve
from dtllm.tasks.ihtc.generate.generator import GenParams, generate
from dtllm.tasks.ihtc.model import Instance, Solution, evaluate
from dtllm.tasks.ihtc.model.greedy import assign_nurses, default_order, greedy_best
from dtllm.tasks.ihtc.model.nursing import evaluate_plan
from dtllm.tasks.ihtc.paths import TOY_JSON

from .conftest import make_data, patient
from .test_exact_generate import micro


@pytest.mark.parametrize("seed", range(8))
def test_equals_brute_force_over_nurses(seed):
    instance = Instance(micro(seed))
    cells = [(s, r) for s in range(instance.shifts) for r in range(2)]
    options = [None, *itertools.product(range(2), range(2), range(2))]
    checked = 0
    for choice in itertools.product(options, repeat=3):
        plan = {p: c for p, c in enumerate(choice) if c is not None}
        result = evaluate_plan(instance, plan)
        assert result.evaluation.feasible == evaluate(instance, Solution(plan, assign_nurses(instance, plan))).feasible
        if not result.evaluation.feasible:
            continue
        checked += 1
        if checked > 25:
            break
        truth = min(evaluate(instance, Solution(plan, [(n, s, r) for n, (s, r) in zip(nurses, cells)])).total_cost
                    for nurses in itertools.product(range(2), repeat=len(cells)))
        assert result.proven and result.evaluation.total_cost == truth


@pytest.mark.parametrize("data", [json.loads(TOY_JSON.read_text()), generate(3, GenParams(10, 7, 3)).data],
                         ids=["toy", "generated"])
def test_full_optimum_reachable_through_patients(data):
    instance = Instance(data)
    exact = solve(instance, time_limit=60, workers=4)
    assert exact.status == "OPTIMAL"
    result = evaluate_plan(instance, exact.solution.patients)
    assert result.proven and result.evaluation.total_cost == exact.value


def test_deterministic_and_not_worse_than_greedy():
    instance = Instance(generate(4, GenParams(10, 14, 3)).data)
    value, solution = greedy_best(instance, 5)
    first = evaluate_plan(instance, solution.patients)
    backwards = dict(reversed(solution.patients.items()))
    assert evaluate_plan(instance, backwards).solution.nurses == first.solution.nurses
    assert first.evaluation.total_cost <= value
    short = evaluate_plan(instance, solution.patients, det_limit=1e-6)
    assert first.evaluation.total_cost <= short.evaluation.total_cost <= value


def test_infeasible_plan_reports_violations():
    instance = Instance(make_data([patient("p0", mandatory=True), patient("p1")]))
    result = evaluate_plan(instance, {1: (0, 0, 0)})
    assert not result.proven and result.evaluation.violations["MandatoryUnscheduledPatients"] == 1
    assert default_order(instance)[0] == 0
