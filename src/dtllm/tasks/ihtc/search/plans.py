"""Бесплатные операции с планами по пациентам: проверка допустимости по открытым данным задачи,
свободные места, случайное и жадное построение, ходы.

Стоимость здесь не считается: её методы узнают только через evaluate_plan. Данные, по которым
проверяется допустимость (время хирургов и операционных, вместимость, пол, несовместимые палаты,
окна дней, смены медсестёр), агенту тоже видны.
"""

from random import Random

from ..model.greedy import _place_patients, default_order
from ..model.instance import Instance
from ..model.nursing import Patients

Slot = tuple[int, int, int]  # (день, палата, операционная)
MOVES = ("day", "room", "theater", "drop", "add", "exchange")


def plan_key(plan: Patients) -> tuple:
    return tuple(sorted(plan.items()))


def violates(instance: Instance, plan: Patients) -> bool:
    """True, если план нарушает хотя бы одно жёсткое ограничение, зависящее от пациентов."""
    days = instance.days
    if any(x.mandatory and p not in plan for p, x in enumerate(instance.patients)):
        return True
    stay: dict[tuple[int, int], list[str]] = {}
    for occ in instance.occupants:
        for d in range(occ.los):
            stay.setdefault((occ.room, d), []).append(occ.gender)
    theater, surgeon = {}, {}
    for p, (day, room, t) in plan.items():
        x = instance.patients[p]
        if not x.release <= day <= instance.last_day(p) or day >= days or room in x.incompatible:
            return True
        theater[t, day] = theater.get((t, day), 0) + x.duration
        surgeon[x.surgeon, day] = surgeon.get((x.surgeon, day), 0) + x.duration
        for d in range(day, min(days, day + x.los)):
            stay.setdefault((room, d), []).append(x.gender)
    if any(load > instance.theater_time[t][d] for (t, d), load in theater.items()):
        return True
    if any(load > instance.surgeon_time[u][d] for (u, d), load in surgeon.items()):
        return True
    for (room, d), genders in stay.items():
        if len(genders) > instance.capacity[room] or len(set(genders)) > 1:
            return True
        if any(not instance.available[s] for s in range(d * instance.per_day, (d + 1) * instance.per_day)):
            return True
    return False


def free_slots(instance: Instance, plan: Patients, p: int) -> list[Slot]:
    """Все места пациента p, при которых он не нарушает ограничений вместе с остальными из plan."""
    x, days = instance.patients[p], instance.days
    others = {q: v for q, v in plan.items() if q != p}
    stay: dict[tuple[int, int], list[str]] = {}
    for occ in instance.occupants:
        for d in range(occ.los):
            stay.setdefault((occ.room, d), []).append(occ.gender)
    theater, surgeon = {}, {}
    for q, (day, room, t) in others.items():
        y = instance.patients[q]
        theater[t, day] = theater.get((t, day), 0) + y.duration
        surgeon[y.surgeon, day] = surgeon.get((y.surgeon, day), 0) + y.duration
        for d in range(day, min(days, day + y.los)):
            stay.setdefault((room, d), []).append(y.gender)
    out = []
    for day in range(x.release, min(days, instance.last_day(p) + 1)):
        if surgeon.get((x.surgeon, day), 0) + x.duration > instance.surgeon_time[x.surgeon][day]:
            continue
        span = range(day, min(days, day + x.los))
        rooms = [r for r in range(len(instance.room_ids)) if r not in x.incompatible and all(
            len(stay.get((r, d), ())) < instance.capacity[r] and all(g == x.gender for g in stay.get((r, d), ()))
            and all(instance.available[s] for s in range(d * instance.per_day, (d + 1) * instance.per_day))
            for d in span)]
        theaters = [t for t in range(len(instance.theater_ids))
                    if theater.get((t, day), 0) + x.duration <= instance.theater_time[t][day]]
        out += [(day, r, t) for r in rooms for t in theaters]
    return out


def greedy_plan(instance: Instance, rng: Random, skip_prob: float = 0.0, mandatory_first: bool = True) -> Patients:
    """Жадное построение (model.greedy) со случайным порядком пациентов; необязательный пациент
    с вероятностью skip_prob не предлагается. Может быть недопустимым (не уместился обязательный)."""
    order = [p for p in default_order(instance)
             if instance.patients[p].mandatory or rng.random() >= skip_prob]
    order.sort(key=lambda p: (mandatory_first and not instance.patients[p].mandatory, rng.random()))
    return dict(sorted(_place_patients(instance, order).items()))


def random_plan(instance: Instance, rng: Random, skip_prob: float) -> Patients | None:
    """Случайный план: пациенты в случайном порядке (обязательные раньше), место равновероятно из
    свободных. None, если обязательному не нашлось места."""
    order = sorted(range(len(instance.patients)),
                   key=lambda p: (not instance.patients[p].mandatory, rng.random()))
    plan: Patients = {}
    for p in order:
        mandatory = instance.patients[p].mandatory
        if not mandatory and rng.random() < skip_prob:
            continue
        slots = free_slots(instance, plan, p)
        if slots:
            plan[p] = rng.choice(slots)
        elif mandatory:
            return None
    return dict(sorted(plan.items()))


def _change(instance: Instance, plan: Patients, rng: Random, axis: int) -> Patients | None:
    """Сменить день (axis 0), палату (1) или операционную (2) пациента; остальное по возможности то же."""
    if not plan:
        return None
    p = rng.choice(sorted(plan))
    current = plan[p]
    slots = [s for s in free_slots(instance, plan, p) if s[axis] != current[axis]]
    if not slots:
        return None
    value = rng.choice(sorted({s[axis] for s in slots}))
    slots = [s for s in slots if s[axis] == value]
    same = max(sum(a == b for a, b in zip(s, current)) for s in slots)
    out = dict(plan)
    out[p] = rng.choice([s for s in slots if sum(a == b for a, b in zip(s, current)) == same])
    return out


def move(instance: Instance, plan: Patients, rng: Random, kind: str) -> Patients | None:
    """Один случайный ход; результат допустим, иначе None."""
    if kind in ("day", "room", "theater"):
        return _change(instance, plan, rng, ("day", "room", "theater").index(kind))
    optional = [p for p, x in enumerate(instance.patients) if not x.mandatory]
    out = dict(plan)
    if kind == "drop":
        inside = [p for p in optional if p in plan]
        if not inside:
            return None
        del out[rng.choice(inside)]
    elif kind == "add":
        outside = [p for p in range(len(instance.patients)) if p not in plan]
        if not outside:
            return None
        p = rng.choice(outside)
        slots = free_slots(instance, plan, p)
        if not slots:
            return None
        out[p] = rng.choice(slots)
    elif kind == "exchange":
        if not plan:
            return None
        a = rng.choice(sorted(plan))
        rest = [p for p in range(len(instance.patients)) if p != a]
        if not rest:
            return None
        b = rng.choice(rest)
        slot_a, slot_b = plan[a], plan.get(b)
        out[b] = slot_a
        if slot_b is None:
            del out[a]
        else:
            out[a] = slot_b
    else:
        raise ValueError(f"неизвестный ход: {kind}")
    out = dict(sorted(out.items()))
    return None if violates(instance, out) else out


def neighbor(instance: Instance, plan: Patients, rng: Random) -> Patients | None:
    out = move(instance, plan, rng, rng.choice(MOVES))
    return None if out is None or out == plan else dict(sorted(out.items()))
