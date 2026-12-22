"""Разобранный экземпляр IHTP: индексы вместо строковых id, глобальные смены s = day * S + shift.

Приёмы разбора повторяют IHTP_Input из IHTP_Validator.cc: пол "A", всё прочее "B";
due day читается только у обязательных; у необязательных последний день поступления days - 1.
"""

from dataclasses import dataclass

WEIGHT_KEYS = ("room_mixed_age", "room_nurse_skill", "continuity_of_care", "nurse_eccessive_workload",
               "open_operating_theater", "surgeon_transfer", "patient_delay", "unscheduled_optional")


@dataclass(frozen=True)
class Person:
    """Пациент или жилец (occupant)."""

    id: str
    gender: str  # "A" или "B"
    age: int  # номер возрастной группы
    los: int  # длительность пребывания, дней
    workload: tuple[int, ...]  # по сменам от начала пребывания
    skill: tuple[int, ...]


@dataclass(frozen=True)
class Occupant(Person):
    room: int = 0


@dataclass(frozen=True)
class Patient(Person):
    mandatory: bool = False
    release: int = 0
    due: int | None = None
    duration: int = 0
    surgeon: int = 0
    incompatible: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Nurse:
    id: str
    skill: int
    shifts: tuple[int, ...]  # глобальные индексы смен в порядке файла (повторы сохраняются)
    max_load: dict[int, int]  # смена -> предел (при повторе действует последний)


class Instance:
    def __init__(self, data: dict):
        self.data = data
        self.days: int = data["days"]
        self.shift_types: list[str] = list(data["shift_types"])
        self.per_day = len(self.shift_types)
        self.shifts = self.days * self.per_day
        self.weights: tuple[int, ...] = tuple(data["weights"][key] for key in WEIGHT_KEYS)
        ages = list(data["age_groups"])
        self.n_ages = len(ages)
        self.skill_levels: int = data["skill_levels"]

        self.room_ids = [r["id"] for r in data["rooms"]]
        self.capacity = [r["capacity"] for r in data["rooms"]]
        self.theater_ids = [t["id"] for t in data["operating_theaters"]]
        self.theater_time = [list(t["availability"]) for t in data["operating_theaters"]]
        self.surgeon_ids = [s["id"] for s in data["surgeons"]]
        self.surgeon_time = [list(s["max_surgery_time"]) for s in data["surgeons"]]

        self.room_index = {x: i for i, x in enumerate(self.room_ids)}
        self.theater_index = {x: i for i, x in enumerate(self.theater_ids)}
        surgeon_index = {x: i for i, x in enumerate(self.surgeon_ids)}

        def person(raw: dict) -> dict:
            n = raw["length_of_stay"] * self.per_day
            if len(raw["workload_produced"]) < n or len(raw["skill_level_required"]) < n:
                raise ValueError(f"{raw['id']}: массивы по сменам короче пребывания")
            return dict(id=raw["id"], gender="A" if raw["gender"] == "A" else "B",
                        age=ages.index(raw["age_group"]), los=raw["length_of_stay"],
                        workload=tuple(raw["workload_produced"][:n]), skill=tuple(raw["skill_level_required"][:n]))

        self.occupants: list[Occupant] = []
        for raw in data["occupants"]:
            if raw["length_of_stay"] > self.days:
                # валидатор здесь выходит за границу массива: такие экземпляры не принимаем
                raise ValueError(f"{raw['id']}: пребывание жильца длиннее горизонта")
            self.occupants.append(Occupant(**person(raw), room=self.room_index[raw["room_id"]]))

        self.patients: list[Patient] = []
        for raw in data["patients"]:
            self.patients.append(Patient(
                **person(raw), mandatory=bool(raw["mandatory"]), release=raw["surgery_release_day"],
                due=raw["surgery_due_day"] if raw["mandatory"] else None, duration=raw["surgery_duration"],
                surgeon=surgeon_index[raw["surgeon_id"]],
                incompatible=frozenset(self.room_index[r] for r in raw.get("incompatible_room_ids") or [])))
        self.patient_index = {p.id: i for i, p in enumerate(self.patients)}

        self.nurses: list[Nurse] = []
        for raw in data["nurses"]:
            shifts, loads = [], {}
            for w in raw["working_shifts"]:
                s = w["day"] * self.per_day + self.shift_types.index(w["shift"])
                shifts.append(s)
                loads[s] = w["max_load"]
            self.nurses.append(Nurse(raw["id"], raw["skill_level"], tuple(shifts), loads))
        self.nurse_index = {n.id: i for i, n in enumerate(self.nurses)}
        self.available: list[list[int]] = [[] for _ in range(self.shifts)]
        for i, nurse in enumerate(self.nurses):
            for s in dict.fromkeys(nurse.shifts):
                self.available[s].append(i)

    def last_day(self, p: int) -> int:
        patient = self.patients[p]
        return patient.due if patient.mandatory else self.days - 1
