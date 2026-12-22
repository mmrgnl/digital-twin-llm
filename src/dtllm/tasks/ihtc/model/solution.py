"""Решение IHTP: назначения пациентов (день, палата, операционная) и палат медсёстрам по сменам."""

from dataclasses import dataclass, field

from .instance import Instance


@dataclass
class Solution:
    """Все значения заданы индексами экземпляра.

    patients: пациент -> (день поступления, палата, операционная); отсутствие = не запланирован.
    nurses:   тройки (медсестра, глобальная смена, палата). Порядок значим только при повторах
              (два назначения на одну палату и смену): как в валидаторе, «последняя медсестра
              палаты» выигрывает, а нагрузка считается у всех.
    """

    patients: dict[int, tuple[int, int, int]] = field(default_factory=dict)
    nurses: list[tuple[int, int, int]] = field(default_factory=list)

    @classmethod
    def from_json(cls, instance: Instance, data: dict) -> "Solution":
        solution = cls()
        for item in data.get("patients", []):
            if item.get("admission_day") == "none":
                continue
            p = instance.patient_index[item["id"]]
            if p in solution.patients:
                raise ValueError(f"пациент {item['id']} назначен дважды")
            solution.patients[p] = (item["admission_day"], instance.room_index[item["room"]],
                                    instance.theater_index[item["operating_theater"]])
        for item in data.get("nurses", []):
            n = instance.nurse_index[item["id"]]
            for a in item.get("assignments", []):
                s = a["day"] * instance.per_day + instance.shift_types.index(a["shift"])
                solution.nurses.extend((n, s, instance.room_index[r]) for r in a["rooms"])
        return solution

    def to_json(self, instance: Instance) -> dict:
        patients = []
        for p, patient in enumerate(instance.patients):
            if p in self.patients:
                day, room, theater = self.patients[p]
                patients.append({"id": patient.id, "admission_day": day, "room": instance.room_ids[room],
                                 "operating_theater": instance.theater_ids[theater]})
            else:
                patients.append({"id": patient.id, "admission_day": "none"})
        # идущие подряд тройки одной медсестры и смены объединяются, общий порядок сохраняется
        nurses: list[dict] = []
        for n, s, r in self.nurses:
            if not nurses or nurses[-1]["id"] != instance.nurses[n].id:
                nurses.append({"id": instance.nurses[n].id, "assignments": []})
            items = nurses[-1]["assignments"]
            day, shift = s // instance.per_day, instance.shift_types[s % instance.per_day]
            if not items or (items[-1]["day"], items[-1]["shift"]) != (day, shift):
                items.append({"day": day, "shift": shift, "rooms": []})
            items[-1]["rooms"].append(instance.room_ids[r])
        return {"patients": patients, "nurses": nurses}
