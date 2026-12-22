"""Разложение показателей оценщика на конкретные нарушения и источники штрафа.

Повторяет обход `model.evaluate`, но сохраняет, где и из-за кого возникла каждая единица показателя.
Суммы `amount` по каждому виду равны значениям `Evaluation.violations` и `Evaluation.costs`
(проверяется тестом на случайных планах).
"""

from collections import defaultdict
from typing import NamedTuple

from dtllm.tasks.ihtc.model.instance import Instance
from dtllm.tasks.ihtc.model.solution import Solution


class Item(NamedTuple):
    kind: str  # вид нарушения или стоимости из model.evaluate
    day: int | None
    where: str | None  # палата, операционная, хирург или медсестра (для перегрузки)
    who: tuple[str, ...]  # пациенты и жильцы
    amount: int  # невзвешенное количество


def _layout(instance: Instance, solution: Solution):
    """(палата, день) -> [(id, человек, первая смена)] и загрузки операционных и хирургов."""
    stay: dict[tuple[int, int], list] = defaultdict(list)
    for occ in instance.occupants:
        for d in range(occ.los):
            stay[occ.room, d].append((occ.id, occ, 0))
    theaters: dict[tuple[int, int], list[int]] = defaultdict(list)  # (операционная, день) -> пациенты
    surgeons: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)  # (хирург, день) -> (пациент, опер.)
    for p, (day, room, theater) in sorted(solution.patients.items()):
        patient = instance.patients[p]
        for d in range(day, min(instance.days, day + patient.los)):
            stay[room, d].append((patient.id, patient, day * instance.per_day))
        theaters[theater, day].append(p)
        surgeons[patient.surgeon, day].append((p, theater))
    return stay, theaters, surgeons


def violation_items(instance: Instance, solution: Solution) -> list[Item]:
    stay, theaters, surgeons = _layout(instance, solution)
    patients = instance.patients
    out: list[Item] = []
    for p, (day, room, _) in sorted(solution.patients.items()):
        patient = patients[p]
        if room in patient.incompatible:
            out.append(Item("PatientRoomCompatibility", day, instance.room_ids[room], (patient.id,), 1))
        if day < patient.release or day > instance.last_day(p):
            out.append(Item("AdmissionDay", day, None, (patient.id,), 1))
    for p, patient in enumerate(patients):
        if p not in solution.patients and patient.mandatory:
            out.append(Item("MandatoryUnscheduledPatients", None, None, (patient.id,), 1))
    for (t, day), members in theaters.items():
        excess = sum(patients[p].duration for p in members) - instance.theater_time[t][day]
        if excess > 0:
            out.append(Item("OperatingTheaterOvertime", day, instance.theater_ids[t],
                            tuple(patients[p].id for p in members), excess))
    for (s, day), members in surgeons.items():
        excess = sum(patients[p].duration for p, _ in members) - instance.surgeon_time[s][day]
        if excess > 0:
            out.append(Item("SurgeonOvertime", day, instance.surgeon_ids[s],
                            tuple(patients[p].id for p, _ in members), excess))
    covered = {(r, s) for _, s, r in solution.nurses}
    for (room, day), people in stay.items():
        ids = tuple(pid for pid, _, _ in people)
        name = instance.room_ids[room]
        if len(people) > instance.capacity[room]:
            out.append(Item("RoomCapacity", day, name, ids, len(people) - instance.capacity[room]))
        a = sum(1 for _, person, _ in people if person.gender == "A")
        if min(a, len(people) - a):
            out.append(Item("RoomGenderMix", day, name, ids, min(a, len(people) - a)))
        uncovered = sum((room, s) not in covered
                        for s in range(day * instance.per_day, (day + 1) * instance.per_day))
        if uncovered:
            out.append(Item("UncoveredRoom", day, name, ids, uncovered))
    for (_, s), n in {(r, s): n for n, s, r in solution.nurses}.items():  # последняя медсестра палаты
        if s not in instance.nurses[n].max_load:
            out.append(Item("NursePresence", s // instance.per_day, instance.nurses[n].id, (), 1))
    return out


def cost_items(instance: Instance, solution: Solution) -> list[Item]:
    stay, theaters, surgeons = _layout(instance, solution)
    patients, per_day = instance.patients, instance.per_day
    out: list[Item] = []
    for p, (day, _, _) in sorted(solution.patients.items()):
        if day > patients[p].release:
            out.append(Item("PatientDelay", day, None, (patients[p].id,), day - patients[p].release))
    for p, patient in enumerate(patients):
        if p not in solution.patients and not patient.mandatory:
            out.append(Item("ElectiveUnscheduledPatients", None, None, (patient.id,), 1))
    for (t, day), members in theaters.items():
        out.append(Item("OpenOperatingTheater", day, instance.theater_ids[t],
                        tuple(patients[p].id for p in members), 1))
    for (s, day), members in surgeons.items():
        used = {t for _, t in members}
        if len(used) > 1:
            out.append(Item("SurgeonTransfer", day, instance.surgeon_ids[s],
                            tuple(patients[p].id for p, _ in members), len(used) - 1))
    for (room, day), people in stay.items():
        ages = [person.age for _, person, _ in people]
        if max(ages) > min(ages):
            out.append(Item("RoomAgeMix", day, instance.room_ids[room], tuple(pid for pid, _, _ in people),
                            max(ages) - min(ages)))

    room_nurse = {(r, s): n for n, s, r in solution.nurses}
    assigned: dict[tuple[int, int], list[int]] = defaultdict(list)
    current: dict[tuple[str, int], int] = {}
    for n, s, r in solution.nurses:
        assigned[n, s].append(r)
        for pid, _, _ in stay.get((r, s // per_day), ()):
            current[pid, s] = n
    seen: dict[str, set[int]] = defaultdict(set)
    for (pid, _), n in current.items():
        seen[pid].add(n)
    out += [Item("ContinuityOfCare", None, None, (pid,), len(nurses)) for pid, nurses in seen.items()]

    lack: dict[str, int] = defaultdict(int)
    for (room, day), people in stay.items():
        for s in range(day * per_day, (day + 1) * per_day):
            n = room_nurse.get((room, s))
            if n is None:
                continue
            for pid, person, first in people:
                lack[pid] += max(0, person.skill[s - first] - instance.nurses[n].skill)
    out += [Item("RoomSkillLevel", None, None, (pid,), value) for pid, value in lack.items() if value]

    for n, nurse in enumerate(instance.nurses):
        excess: dict[int, int] = defaultdict(int)
        for s in nurse.shifts:  # повтор смены в графике удваивает перегрузку, как в оценщике
            load = sum(person.workload[s - first]
                       for r in assigned.get((n, s), ())
                       for _, person, first in stay.get((r, s // per_day), ()))
            excess[s] += max(0, load - nurse.max_load[s])
        for s, value in excess.items():
            if value:
                who = tuple(pid for r in assigned[n, s] for pid, _, _ in stay.get((r, s // per_day), ()))
                out.append(Item("ExcessiveNurseWorkload", s // per_day, nurse.id, who, value))
    return out
