"""Простая жадная эвристика: сначала пациенты по одному, потом медсёстры по сменам.

Служит проверкой выполнимости и мерой нетривиальности задач (достигает ли жадный выбор
оптимума), а также начальной подсказкой решателю. Детерминирована.

Пациенты: обязательные раньше (по due, затем release), затем необязательные (по release);
для каждого берётся допустимое (день, палата, операционная) с наименьшей прибавкой
задержки, открытия операционной, переезда хирурга и разброса возрастов. Необязательный
пропускается, если прибавка дороже штрафа за отказ. Медсёстры: по сменам и палатам,
наименьшая прибавка квалификации, перегрузки и новой медсестры.
"""

import random

from .evaluate import evaluate
from .instance import Instance
from .solution import Solution


def _place_patients(instance: Instance, order: list[int]) -> dict:
    w_age, _, _, _, w_open, w_transfer, w_delay, w_skip = instance.weights
    stay = {(r, d): [] for r in range(len(instance.room_ids)) for d in range(instance.days)}
    for occ in instance.occupants:
        for d in range(occ.los):
            stay[occ.room, d].append(occ)
    theater_load, surgeon_load, surgeon_theaters = {}, {}, {}
    chosen: dict[int, tuple[int, int, int]] = {}
    for p in order:
        patient = instance.patients[p]
        best = None
        for day in range(patient.release, min(instance.days, instance.last_day(p) + 1)):
            surgeon_key = (patient.surgeon, day)
            if surgeon_load.get(surgeon_key, 0) + patient.duration > instance.surgeon_time[patient.surgeon][day]:
                continue
            span = range(day, min(instance.days, day + patient.los))
            rooms = []
            for r in range(len(instance.room_ids)):
                if r in patient.incompatible:
                    continue
                if any(len(stay[r, d]) >= instance.capacity[r]
                       or any(x.gender != patient.gender for x in stay[r, d]) for d in span):
                    continue
                age = 0
                for d in span:
                    ages = [x.age for x in stay[r, d]]
                    if ages:
                        age += max(ages + [patient.age]) - min(ages + [patient.age]) - (max(ages) - min(ages))
                rooms.append((age * w_age, r))
            if not rooms:
                continue
            theaters = []
            for t in range(len(instance.theater_ids)):
                load = theater_load.get((t, day), 0)
                if load + patient.duration > instance.theater_time[t][day]:
                    continue
                used = surgeon_theaters.get(surgeon_key, set())
                theaters.append(((0 if load else w_open) + (w_transfer if used and t not in used else 0), t))
            if not theaters:
                continue
            room_cost, room = min(rooms)
            theater_cost, theater = min(theaters)
            cost = room_cost + theater_cost + w_delay * (day - patient.release)
            if best is None or cost < best[0]:
                best = (cost, day, room, theater)
        if best is None or (not patient.mandatory and best[0] > w_skip):
            continue
        _, day, room, theater = best
        chosen[p] = (day, room, theater)
        for d in range(day, min(instance.days, day + patient.los)):
            stay[room, d].append(patient)
        theater_load[theater, day] = theater_load.get((theater, day), 0) + patient.duration
        surgeon_load[patient.surgeon, day] = surgeon_load.get((patient.surgeon, day), 0) + patient.duration
        surgeon_theaters.setdefault((patient.surgeon, day), set()).add(theater)
    return chosen


def assign_nurses(instance: Instance, patients: dict[int, tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    _, w_skill, w_continuity, w_load, *_ = instance.weights
    stay: dict[tuple[int, int], list] = {}
    for o, occ in enumerate(instance.occupants):
        for d in range(occ.los):
            stay.setdefault((occ.room, d), []).append((occ, 0, ("o", o)))
    for p, (day, room, _) in sorted(patients.items()):
        patient = instance.patients[p]
        for d in range(day, min(instance.days, day + patient.los)):
            stay.setdefault((room, d), []).append((patient, day * instance.per_day, ("p", p)))
    seen: dict[tuple, set] = {}
    load: dict[tuple[int, int], int] = {}
    result = []
    for s in range(instance.shifts):
        for r in range(len(instance.room_ids)):
            people = stay.get((r, s // instance.per_day))
            if not people or not instance.available[s]:
                continue
            need = sum(person.workload[s - first] for person, first, _ in people)

            def increment(n: int) -> tuple[int, int]:
                nurse = instance.nurses[n]
                skill = sum(max(0, person.skill[s - first] - nurse.skill) for person, first, _ in people)
                have, limit = load.get((n, s), 0), nurse.max_load[s]
                excess = max(0, have + need - limit) - max(0, have - limit)
                new = sum(1 for _, _, key in people if n not in seen.get(key, ()))
                return w_skill * skill + w_load * excess + w_continuity * new, n

            n = min(instance.available[s], key=increment)
            result.append((n, s, r))
            load[n, s] = load.get((n, s), 0) + need
            for _, _, key in people:
                seen.setdefault(key, set()).add(n)
    return result


def default_order(instance: Instance) -> list[int]:
    def key(p: int):
        x = instance.patients[p]
        return (not x.mandatory, x.due if x.mandatory else 0, x.release, p)

    return sorted(range(len(instance.patients)), key=key)


def greedy(instance: Instance, restarts: int = 0, seed: int = 0) -> Solution:
    """Жадное решение. restarts > 0: если обязательные не уместились, пробуются случайные порядки."""
    order = default_order(instance)
    rng = random.Random(seed)
    first = None
    for _ in range(restarts + 1):
        patients = _place_patients(instance, order)
        solution = Solution(patients, assign_nurses(instance, patients))
        if evaluate(instance, solution).feasible:
            return solution
        first = first or solution
        mandatory = [p for p in order if instance.patients[p].mandatory]
        optional = [p for p in order if not instance.patients[p].mandatory]
        rng.shuffle(mandatory)
        order = mandatory + optional
    return first


def greedy_best(instance: Instance, samples: int = 30, seed: int = 0) -> tuple[int | None, Solution | None]:
    """Простой метод с бюджетом: samples жадных построений (первое в обычном порядке, дальше
    случайные порядки пациентов), лучшее допустимое."""
    rng = random.Random(seed)
    order = default_order(instance)
    best = (None, None)
    for i in range(samples):
        if i:
            order = sorted(order, key=lambda p: (not instance.patients[p].mandatory, rng.random()))
        patients = _place_patients(instance, order)
        solution = Solution(patients, assign_nurses(instance, patients))
        result = evaluate(instance, solution)
        if result.feasible and (best[0] is None or result.total_cost < best[0]):
            best = (result.total_cost, solution)
    return best
