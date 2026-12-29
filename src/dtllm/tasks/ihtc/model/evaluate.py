"""Оценщик решения IHTP: 9 видов жёстких нарушений и 8 мягких стоимостей, как в IHTP_Validator.cc.

Отличие от валидатора одно и намеренное: в RoomSkillLevel палата без медсестры не учитывается
(она уже нарушение UncoveredRoom). Валидатор в этом месте читает nurses_vect[-1], то есть
значение не определено. Назначение неработающей медсестры валидатор отклоняет исключением,
оценщик считает его как NursePresence.
"""

from collections import defaultdict
from dataclasses import dataclass

from .instance import Instance
from .solution import Solution

VIOLATIONS = ("RoomGenderMix", "PatientRoomCompatibility", "SurgeonOvertime", "OperatingTheaterOvertime",
              "MandatoryUnscheduledPatients", "AdmissionDay", "RoomCapacity", "NursePresence", "UncoveredRoom")
COSTS = ("RoomAgeMix", "RoomSkillLevel", "ContinuityOfCare", "ExcessiveNurseWorkload",
         "OpenOperatingTheater", "SurgeonTransfer", "PatientDelay", "ElectiveUnscheduledPatients")
# номер веса (в порядке instance.WEIGHT_KEYS) для каждой стоимости из COSTS
_WEIGHT_OF = (0, 1, 2, 3, 4, 5, 6, 7)


@dataclass(frozen=True)
class Evaluation:
    violations: dict[str, int]
    costs: dict[str, int]  # невзвешенные количества
    weighted: dict[str, int]

    @property
    def total_violations(self) -> int:
        return sum(self.violations.values())

    @property
    def total_cost(self) -> int:
        return sum(self.weighted.values())

    @property
    def feasible(self) -> bool:
        return self.total_violations == 0


def evaluate(instance: Instance, solution: Solution) -> Evaluation:
    days, per_day, patients, occupants = instance.days, instance.per_day, instance.patients, instance.occupants
    v = dict.fromkeys(VIOLATIONS, 0)
    c = dict.fromkeys(COSTS, 0)

    # кто лежит в палате в день: (человек, номер его первой смены, ключ человека)
    stay: dict[tuple[int, int], list] = defaultdict(list)
    for o, occ in enumerate(occupants):
        for d in range(occ.los):
            stay[occ.room, d].append((occ, 0, ("o", o)))
    theater_load: dict[tuple[int, int], int] = defaultdict(int)
    surgeon_load: dict[tuple[int, int], int] = defaultdict(int)
    surgeon_theaters: dict[tuple[int, int], set] = defaultdict(set)
    for p, (day, room, theater) in solution.patients.items():
        if not 0 <= day < days:
            raise ValueError(f"день поступления {day} вне горизонта")
        patient = patients[p]
        for d in range(day, min(days, day + patient.los)):
            stay[room, d].append((patient, day * per_day, ("p", p)))
        theater_load[theater, day] += patient.duration
        surgeon_load[patient.surgeon, day] += patient.duration
        surgeon_theaters[patient.surgeon, day].add(theater)
        if room in patient.incompatible:
            v["PatientRoomCompatibility"] += 1
        if day < patient.release or day > instance.last_day(p):
            v["AdmissionDay"] += 1
        c["PatientDelay"] += max(0, day - patient.release)

    for p, patient in enumerate(patients):
        if p not in solution.patients:
            if patient.mandatory:
                v["MandatoryUnscheduledPatients"] += 1
            else:
                c["ElectiveUnscheduledPatients"] += 1

    for (theater, day), load in theater_load.items():
        v["OperatingTheaterOvertime"] += max(0, load - instance.theater_time[theater][day])
    c["OpenOperatingTheater"] = len(theater_load)
    for (surgeon, day), load in surgeon_load.items():
        v["SurgeonOvertime"] += max(0, load - instance.surgeon_time[surgeon][day])
    c["SurgeonTransfer"] = sum(len(t) - 1 for t in surgeon_theaters.values())

    for (room, _day), people in stay.items():
        v["RoomCapacity"] += max(0, len(people) - instance.capacity[room])
        a = sum(1 for person, _, _ in people if person.gender == "A")
        v["RoomGenderMix"] += min(a, len(people) - a)
        ages = [person.age for person, _, _ in people]
        c["RoomAgeMix"] += max(ages) - min(ages)

    room_nurse: dict[tuple[int, int], int] = {}
    assigned: dict[tuple[int, int], list[int]] = defaultdict(list)  # (медсестра, смена) -> палаты
    seen: dict[tuple, set] = defaultdict(set)  # человек -> медсёстры
    for n, s, r in solution.nurses:
        room_nurse[r, s] = n
        assigned[n, s].append(r)
    # как AssignNurse: каждое назначение перезаписывает медсестру человека в эту смену
    current: dict[tuple, int] = {}
    for n, s, r in solution.nurses:
        for _person, _first, key in stay.get((r, s // per_day), ()):
            current[key, s] = n
    for (key, _s), n in current.items():
        seen[key].add(n)
    c["ContinuityOfCare"] = sum(len(x) for x in seen.values())

    for (r, s), n in room_nurse.items():
        if s not in instance.nurses[n].max_load:
            v["NursePresence"] += 1

    for (room, day), people in stay.items():
        for s in range(day * per_day, (day + 1) * per_day):
            n = room_nurse.get((room, s))
            if n is None:
                v["UncoveredRoom"] += 1
                continue
            level = instance.nurses[n].skill
            for person, first, _ in people:
                c["RoomSkillLevel"] += max(0, person.skill[s - first] - level)

    for n, nurse in enumerate(instance.nurses):
        for s in nurse.shifts:
            load = sum(person.workload[s - first]
                       for r in assigned.get((n, s), ())
                       for person, first, _ in stay.get((r, s // per_day), ()))
            c["ExcessiveNurseWorkload"] += max(0, load - nurse.max_load[s])

    weighted = {name: c[name] * instance.weights[_WEIGHT_OF[i]] for i, name in enumerate(COSTS)}
    return Evaluation(v, c, weighted)
