"""CP-SAT (toy, сверка с полным перебором на крошечных задачах) и генератор."""

import itertools
import json
import random

import pytest

from dtllm.tasks.ihtc.canon.convert import to_canon
from dtllm.tasks.ihtc.exact.cpsat import solve
from dtllm.tasks.ihtc.exact.run import solve_file
from dtllm.tasks.ihtc.generate.generator import GenParams, generate
from dtllm.tasks.ihtc.model import Instance, Solution, evaluate
from dtllm.tasks.ihtc.model.greedy import greedy, greedy_best
from dtllm.tasks.ihtc.paths import GENERATOR_DIR, TOY_JSON


def micro(seed: int) -> dict:
    """2 дня, 1 смена, 2 палаты, 2 операционные, 3 пациента: перебор всех решений посилен."""
    rng = random.Random(seed)
    days = 2

    def person(pid):
        los = rng.randint(1, 2)
        return {"id": pid, "gender": rng.choice("AB"), "age_group": rng.choice("xyz"), "length_of_stay": los,
                "workload_produced": [rng.randint(1, 4) for _ in range(los)],
                "skill_level_required": [rng.randint(0, 2) for _ in range(los)]}

    patients = []
    for i in range(3):
        item = person(f"p{i}") | {"mandatory": i == 0, "surgery_release_day": rng.randint(0, 1) if i else 0,
                                  "surgery_duration": rng.choice([60, 90]), "surgeon_id": "s0",
                                  "incompatible_room_ids": ["r1"] if rng.random() < 0.3 else []}
        if i == 0:
            item["surgery_due_day"] = 1
        patients.append(item)
    shifts = [{"day": d, "shift": "early", "max_load": rng.randint(2, 5)} for d in range(days)]
    return {
        "days": days, "skill_levels": 3, "shift_types": ["early"], "age_groups": ["x", "y", "z"],
        "weights": {key: rng.randint(1, 9) for key in (
            "room_mixed_age", "room_nurse_skill", "continuity_of_care", "nurse_eccessive_workload",
            "open_operating_theater", "surgeon_transfer", "patient_delay")} | {"unscheduled_optional": 60},
        "rooms": [{"id": "r0", "capacity": 2}, {"id": "r1", "capacity": 3}],
        "operating_theaters": [{"id": f"t{i}", "availability": [rng.choice([90, 150]) for _ in range(days)]}
                               for i in range(2)],
        "surgeons": [{"id": "s0", "max_surgery_time": [180, 180]}],
        "occupants": [person("a0") | {"room_id": "r0"}],
        "patients": patients,
        "nurses": [{"id": f"n{i}", "skill_level": i, "working_shifts": shifts} for i in range(2)],
    }


def brute_force(instance: Instance) -> int | None:
    options = [None, *itertools.product(range(instance.days), range(2), range(2))]
    best = None
    for choice in itertools.product(options, repeat=len(instance.patients)):
        solution = Solution({p: c for p, c in enumerate(choice) if c is not None})
        # медсёстры не влияют на ограничения пациентов: отсекаем заранее
        solution.nurses = [(0, s, r) for s in range(instance.shifts) for r in range(2)]
        if not evaluate(instance, solution).feasible:
            continue
        cells = [(s, r) for s in range(instance.shifts) for r in range(2)]
        for nurses in itertools.product(range(2), repeat=len(cells)):
            solution.nurses = [(n, s, r) for n, (s, r) in zip(nurses, cells)]
            cost = evaluate(instance, solution).total_cost
            best = cost if best is None else min(best, cost)
    return best


@pytest.mark.parametrize("seed", range(8))
def test_cpsat_equals_brute_force(seed):
    instance = Instance(micro(seed))
    truth = brute_force(instance)
    result = solve(instance, time_limit=20, workers=4)
    if truth is None:
        assert result.status == "INFEASIBLE"
    else:
        assert result.status == "OPTIMAL" and result.value == truth


def test_cpsat_repeated_working_shift():
    """Смена, записанная у медсестры дважды, удваивает штраф перегрузки и в точной модели."""
    differs = 0
    for seed in range(8):
        data = micro(seed)
        plain = solve(Instance(data), time_limit=20, workers=4).value
        for nurse in data["nurses"]:
            nurse["working_shifts"] = nurse["working_shifts"] * 2
        instance = Instance(data)
        result = solve(instance, time_limit=20, workers=4)
        assert result.value == brute_force(instance)
        differs += result.value != plain
    assert differs  # повтор действительно влияет на оптимум хотя бы в одной задаче


def test_due_day_beyond_horizon_and_huge_workload():
    data = micro(0)
    data["patients"][0]["surgery_due_day"] = data["days"] + 1
    for item in data["patients"] + data["occupants"]:
        item["workload_produced"] = [200_000] * item["length_of_stay"]
    instance = Instance(data)
    greedy(instance)
    result = solve(instance, time_limit=20, workers=4)
    assert result.status == "OPTIMAL" and result.value == brute_force(instance)


def test_toy_optimal_and_snapshot(tmp_path):
    record = solve_file(TOY_JSON, tmp_path, 60, 4, False)
    assert record["status"] == "OPTIMAL" and record["value"] == record["bound"] == 219
    assert record["solver"].startswith("ortools")
    instance = Instance(json.loads(TOY_JSON.read_text()))
    result = evaluate(instance, Solution.from_json(instance, record["solution"]))
    assert result.feasible and result.total_cost == 219
    if record["validator"] is not None:
        assert record["validator"] == {"total_violations": 0, "total_cost": 219}
    assert solve_file(TOY_JSON, tmp_path, 60, 4, False) == record  # готовый снимок не пересчитывается


@pytest.mark.parametrize("params", [GenParams(8, 7, 2), GenParams(12, 14, 3), GenParams(20, 7, 2)])
def test_generator(params):
    random.seed(1)
    state = random.getstate()
    first = generate(5, params)
    assert random.getstate() == state
    assert generate(5, params).data == first.data
    assert generate(6, params).data != first.data
    instance = Instance(first.data)
    to_canon(first.data, "gen")
    assert len(instance.patients) == params.patients and instance.days == params.days
    assert len(instance.room_ids) == params.rooms
    assert all(o.los <= params.days for o in instance.occupants)
    assert evaluate(instance, greedy(instance, restarts=50)).feasible
    assert not (GENERATOR_DIR / "__pycache__").exists()


def test_greedy_best_not_worse_than_greedy():
    instance = Instance(json.loads(TOY_JSON.read_text()))
    plain = evaluate(instance, greedy(instance))
    value, solution = greedy_best(instance, 10)
    assert value <= plain.total_cost
    assert evaluate(instance, solution).total_cost == value


def test_power():
    from dtllm.tasks.ihtc.power import binomial_power, paired_power

    assert paired_power(40, 0.5, 0.025) > paired_power(20, 0.5, 0.025) > 0.025
    assert abs(paired_power(30, 0.0, 0.025) - 0.025) < 1e-6
    assert binomial_power(30, 0.5, 0.5, 0.025) <= 0.025
