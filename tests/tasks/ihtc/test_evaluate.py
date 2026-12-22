"""Каждый из 9 видов нарушений и 8 стоимостей на искусственных решениях (без валидатора).

Те же случаи сверяются с официальным валидатором, если он собран.
"""

import pytest

from dtllm.tasks.ihtc.model import COSTS, VIOLATIONS
from dtllm.tasks.ihtc.validator.run import run_validator

from .conftest import make_data, needs_validator, patient, solve_by_hand

BASE = {"p0": (0, "r0", "t0"), "p1": (0, "r0", "t0")}


def occupant(**over):
    base = {"id": "a0", "gender": "A", "age_group": "adult", "length_of_stay": 1,
            "workload_produced": [1, 1], "skill_level_required": [0, 0], "room_id": "r0"}
    base.update(over)
    return base


def case(patients=None, occupants=None, admissions=BASE, **kwargs):
    return make_data(patients, occupants), admissions, kwargs


def two(**over):
    return [patient("p0"), patient("p1", **over)]


# имя показателя -> (случай, ожидаемое количество)
CASES = {
    "RoomGenderMix": (case(two(gender="B")), 2),
    "PatientRoomCompatibility": (case(two(incompatible_room_ids=["r0"])), 1),
    "SurgeonOvertime": (case(two(surgery_duration=90)), 30),
    "OperatingTheaterOvertime": (case(two(surgery_duration=60), admissions=BASE) , 20),
    "MandatoryUnscheduledPatients": (case(two(mandatory=True), admissions={"p0": (0, "r0", "t0")}), 1),
    "AdmissionDay": (case(two(surgery_release_day=1)), 1),
    "RoomCapacity": (case(occupants=[occupant()]), 1),
    "NursePresence": (case(nurses=[("n1", 2, "r0"), ("n0", 0, "r0"), ("n0", 1, "r0"), ("n0", 3, "r0")]), 1),
    "UncoveredRoom": (case(nurses=[("n0", 0, "r0"), ("n0", 1, "r0"), ("n0", 2, "r0")]), 1),
    "RoomAgeMix": (case(two(age_group="elderly")), 2),
    "RoomSkillLevel": (case(two(skill_level_required=[2, 0, 0, 1])), 3),
    "ContinuityOfCare": (case(), 2),
    "ExcessiveNurseWorkload": (case(two(workload_produced=[12, 1, 1, 1])), 3),
    "OpenOperatingTheater": (case(), 1),
    "SurgeonTransfer": (case(admissions={"p0": (0, "r0", "t0"), "p1": (0, "r0", "t1")}), 1),
    "PatientDelay": (case(admissions={"p0": (0, "r0", "t0"), "p1": (2, "r0", "t0")}), 2),
    "ElectiveUnscheduledPatients": (case(admissions={"p0": (0, "r0", "t0")}), 1),
}


def build(name):
    (data, admissions, kwargs), expected = CASES[name]
    if name == "OperatingTheaterOvertime":
        data["operating_theaters"][0]["availability"] = [100, 100, 100]  # 60 + 60 > 100
    return data, admissions, kwargs, expected


def test_all_kinds_covered():
    assert set(CASES) == set(VIOLATIONS) | set(COSTS)


@pytest.mark.parametrize("name", CASES)
def test_kind(name):
    data, admissions, kwargs, expected = build(name)
    _, _, result = solve_by_hand(data, admissions, **kwargs)
    assert (result.violations | result.costs)[name] == expected


def test_weights_and_totals():
    data, admissions, kwargs, _ = build("SurgeonTransfer")
    instance, _, result = solve_by_hand(data, admissions, **kwargs)
    assert result.weighted["SurgeonTransfer"] == 13
    assert result.total_cost == sum(result.weighted.values())
    assert result.feasible


def test_stay_beyond_horizon_and_delay():
    data = make_data([patient("p0", length_of_stay=2)])
    _, _, result = solve_by_hand(data, {"p0": (2, "r0", "t0")})
    assert result.feasible and result.costs["PatientDelay"] == 2
    assert result.costs["ContinuityOfCare"] == 1


def repeated_shift():
    """Смена 0 у n0 записана дважды: штраф перегрузки удваивается, действует последний предел."""
    data = make_data(two(workload_produced=[12, 1, 1, 1]))
    data["nurses"][0]["working_shifts"] = [*data["nurses"][0]["working_shifts"],
                                           {"day": 0, "shift": "early", "max_load": 9}]
    return data


def test_repeated_working_shift_counts_twice():
    _, _, result = solve_by_hand(repeated_shift(), BASE)
    assert result.costs["ExcessiveNurseWorkload"] == 2 * (12 + 1 - 9)


@needs_validator
def test_repeated_working_shift_matches_validator():
    data = repeated_shift()
    instance, solution, ours = solve_by_hand(data, BASE)
    assert run_validator(data, solution.to_json(instance))["costs"] == ours.costs


def test_admission_outside_horizon_rejected():
    with pytest.raises(ValueError):
        solve_by_hand(make_data(), {"p0": (3, "r0", "t0")})


@needs_validator
@pytest.mark.parametrize("name", [n for n in CASES if n != "NursePresence"])
def test_kind_matches_validator(name):
    data, admissions, kwargs, _ = build(name)
    instance, solution, ours = solve_by_hand(data, admissions, **kwargs)
    if ours.violations["UncoveredRoom"]:
        skip = {"RoomSkillLevel"}  # в валидаторе значение не определено
    else:
        skip = set()
    theirs = run_validator(data, solution.to_json(instance))
    assert theirs["violations"] == ours.violations
    assert {k: v for k, v in theirs["costs"].items() if k not in skip} == {
        k: v for k, v in ours.costs.items() if k not in skip}


@needs_validator
def test_validator_rejects_absent_nurse():
    data, admissions, kwargs, _ = build("NursePresence")
    instance, solution, _ = solve_by_hand(data, admissions, **kwargs)
    with pytest.raises(RuntimeError):
        run_validator(data, solution.to_json(instance))
