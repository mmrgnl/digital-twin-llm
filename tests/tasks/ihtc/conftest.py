"""Маленький рукотворный экземпляр IHTP и помощники тестов семейства C."""

import pytest

from dtllm.tasks.ihtc.model import Instance, Solution, evaluate
from dtllm.tasks.ihtc.paths import VALIDATOR_BINARY

needs_validator = pytest.mark.skipif(
    not VALIDATOR_BINARY.exists(),
    reason="нет бинарника валидатора: python -m dtllm.tasks.ihtc.validator.build")


def patient(pid, **over):
    base = {"id": pid, "mandatory": False, "gender": "A", "age_group": "adult", "length_of_stay": 2,
            "surgery_release_day": 0, "surgery_duration": 60, "surgeon_id": "s0", "incompatible_room_ids": [],
            "workload_produced": [1] * 4, "skill_level_required": [0] * 4}
    base.update(over)
    if base["mandatory"]:
        base.setdefault("surgery_due_day", 2)
    return base


def make_data(patients=None, occupants=None):
    """3 дня, смены early и late, 2 палаты, 2 операционные, 2 хирурга, медсёстры n0 (все смены) и n1."""
    every = [{"day": d, "shift": s, "max_load": 10} for d in range(3) for s in ("early", "late")]
    return {
        "days": 3, "skill_levels": 3, "shift_types": ["early", "late"], "age_groups": ["infant", "adult", "elderly"],
        "weights": {"room_mixed_age": 2, "room_nurse_skill": 3, "continuity_of_care": 5,
                    "nurse_eccessive_workload": 7, "open_operating_theater": 11, "surgeon_transfer": 13,
                    "patient_delay": 17, "unscheduled_optional": 100},
        "rooms": [{"id": "r0", "capacity": 2}, {"id": "r1", "capacity": 2}],
        "operating_theaters": [{"id": "t0", "availability": [100, 100, 100]},
                               {"id": "t1", "availability": [100, 100, 100]}],
        "surgeons": [{"id": "s0", "max_surgery_time": [120, 120, 120]},
                     {"id": "s1", "max_surgery_time": [120, 120, 120]}],
        "occupants": occupants or [],
        "patients": patients if patients is not None else [patient("p0"), patient("p1")],
        "nurses": [{"id": "n0", "skill_level": 0, "working_shifts": every},
                   {"id": "n1", "skill_level": 2, "working_shifts": every[:2]}],
    }


def solve_by_hand(data, admissions, nurse="n0", nurses=None):
    """admissions: {id: (день, палата, операционная)}; медсестра nurse во всех палатах всех смен."""
    instance = Instance(data)
    solution = Solution()
    for pid, (day, room, theater) in admissions.items():
        solution.patients[instance.patient_index[pid]] = (day, instance.room_index[room],
                                                          instance.theater_index[theater])
    if nurses is None:
        nurses = [(nurse, s, r) for s in range(instance.shifts) for r in ("r0", "r1")]
    solution.nurses = [(instance.nurse_index[n], s, instance.room_index[r]) for n, s, r in nurses]
    return instance, solution, evaluate(instance, solution)
