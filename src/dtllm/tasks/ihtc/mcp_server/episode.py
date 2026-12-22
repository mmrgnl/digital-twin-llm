"""Логика эпизода MCP-сервера IHTC: состояние, бюджет, инструменты (без транспорта MCP).

Агент решает только по пациентам; медсестёр расставляет программа (`model.nursing.evaluate_plan`). Общий
старт (`model.start.start_plan`) с самого начала является рабочим и лучшим решением и бюджета не тратит.

Бюджет K считает вызовы `evaluate`: списывается каждый вызов, в том числе недопустимое решение и неверные
аргументы. После исчерпания вызов возвращает ошибку «бюджет исчерпан» (журналируется, не списывает). После
`submit` эпизод закрыт.

Агенту не отдаются имя набора, `instance_id`, путь и имя файла, эталон и всё о доказанности. Признак `proven`
расстановки медсестёр и время расчёта пишутся только в журнал. Ответы не содержат времени и случайных
величин: одинаковые вызовы в новом эпизоде дают побайтно тот же ответ.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from dtllm.tasks.ihtc.model.evaluate import COSTS, VIOLATIONS
from dtllm.tasks.ihtc.model.instance import Instance
from dtllm.tasks.ihtc.model.nursing import Patients, PlanResult, evaluate_plan
from dtllm.tasks.ihtc.model.start import start_plan

from .diagnose import Item, cost_items, violation_items
from .journal import Journal, normalize
from .tools import TOOLS, ToolDef

START_ID = "start"
MAX_ANSWER = 2500  # знаков на ответ evaluate (компактный JSON)
SOURCES_PER_KIND = 4
MAX_VIOLATION_ROWS = 30
PLAN_VIOLATION_ROWS = 60

RULES = [
    "Решение: для каждого пациента день приёма (он же день операции), палата, операционная; необязательного "
    "можно не принимать. Пациент лежит в палате дни day..day+los-1 (после последнего дня горизонта не считается).",
    "Жильцы (occupants) уже лежат с дня 0 в своей палате, их переносить нельзя.",
    "Медсестёр расставляет программа после каждого решения, подбирая для данных пациентов наименьший штраф.",
    "Жёсткие ограничения: в палате в один день один пол; палата не из bad_rooms; людей не больше capacity; сумма "
    "минут операций за день не больше времени операционной и времени хирурга; обязательные приняты; "
    "release <= day <= due; у занятой палаты есть медсестра.",
    "Стоимости (штраф = количество * вес): RoomAgeMix: разность номеров возрастных групп (max-min) по каждой "
    "палате и дню; RoomSkillLevel: нехватка квалификации медсестры (по людям и сменам); ContinuityOfCare: число "
    "разных медсестёр у каждого человека; ExcessiveNurseWorkload: нагрузка сверх предела медсестры; "
    "OpenOperatingTheater: занятые пары операционная-день; SurgeonTransfer: лишние операционные хирурга за "
    "день; PatientDelay: day-release; ElectiveUnscheduledPatients: непринятые необязательные.",
    "Цель: наименьшая суммарная стоимость без нарушений.",
    "Таблицы: age это номер в age_groups; skill и load это по цифре на смену подряд с первой смены пребывания.",
]


class ToolFailure(Exception):
    """Ошибка инструмента: текст возвращается агенту."""


@dataclass(frozen=True)
class Record:
    sid: str
    plan: Patients
    result: PlanResult

    @property
    def feasible(self) -> bool:
        return self.result.evaluation.feasible

    @property
    def cost(self) -> int | None:
        return self.result.evaluation.total_cost if self.feasible else None


def _table(columns: list[str], rows: list[list[Any]]) -> dict[str, Any]:
    return {"columns": columns, "rows": rows}


def _size(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False))


def _series(values: tuple[int, ...]) -> Any:
    return "".join(map(str, values)) if all(0 <= v <= 9 for v in values) else list(values)


class Episode:
    def __init__(
        self, inst: Instance, *, budget: int = 30, journal: Journal | None = None,
        canon_info: dict[str, Any] | None = None,
    ) -> None:
        if type(budget) is not int or budget <= 0:
            raise ValueError("--budget: положительное целое.")
        self._inst = inst
        self._budget = budget
        self._remaining = budget
        self._journal = journal or Journal(None)
        self._submitted: str | None = None
        self._closed = False
        self._extra: dict[str, Any] = {}
        self._defs: dict[str, ToolDef] = {t.name: t for t in TOOLS}
        self._handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "get_problem": self._get_problem, "get_nurses": self._get_nurses, "get_plan": self._get_plan,
            "history": self._history, "evaluate": self._evaluate, "submit": self._submit,
        }
        started = perf_counter()
        plan = start_plan(inst)
        start = Record(START_ID, plan, evaluate_plan(inst, plan))
        self._records: dict[str, Record] = {START_ID: start}
        self._current_id = START_ID
        self._best_id: str | None = START_ID if start.feasible else None
        self._journal.write(
            "episode_start", budget=budget, n_patients=len(inst.patients), start=self._journal_solution(start),
            eval_seconds=round(perf_counter() - started, 6), **dict(canon_info or {}),
        )

    # --- публичный интерфейс ---
    @property
    def tool_defs(self) -> list[ToolDef]:
        return list(self._defs.values())

    @property
    def remaining(self) -> int:
        return self._remaining

    @property
    def closed(self) -> bool:
        return self._closed

    def best_solution(self) -> tuple[int | None, dict[str, Any] | None]:
        """Лучшее допустимое решение (стоимость, решение в формате IHTP) для оркестратора."""
        if self._best_id is None:
            return None, None
        best = self._records[self._best_id]
        return best.cost, best.result.solution.to_json(self._inst)

    def call(self, name: str, arguments: Any) -> tuple[dict[str, Any], bool]:
        """Выполнить инструмент: (ответ, это_ошибка). Бюджет, журнал и закрытие эпизода."""
        started = perf_counter()
        tool = self._defs.get(name)
        charged = False
        self._extra = {}
        if tool is None:
            payload: dict[str, Any] = {"error": f"Неизвестный инструмент: {name!r}."}
            is_error = True
        elif self._closed:
            payload, is_error = {"error": "Эпизод закрыт: решение уже сдано (submit)."}, True
        elif tool.kind == "evaluate" and self._remaining <= 0:
            payload, is_error = {"error": "бюджет исчерпан"}, True
        else:
            if tool.kind == "evaluate":
                self._remaining -= 1
                charged = True
            try:
                if not isinstance(arguments, dict):
                    raise ToolFailure("Аргументы должны быть JSON-объектом.")
                payload, is_error = self._handlers[name](arguments), False
            except ToolFailure as failure:
                payload, is_error = {"error": str(failure)}, True
        if tool is not None and tool.kind == "evaluate":
            payload["budget_remaining"] = self._remaining
        self._journal.write(
            "call", tool=name, kind=tool.kind if tool else None, arguments=normalize(arguments),
            is_error=is_error, charged=charged, result=payload, budget_remaining=self._remaining,
            seconds=round(perf_counter() - started, 6), **self._extra,
        )
        if name == "submit" and not is_error:
            self.finish("submitted")
        return payload, is_error

    def finish(self, reason: str) -> None:
        """Итог эпизода в журнал (один раз при сдаче; при закрытии сервера, если сдачи не было)."""
        if self._closed and reason != "submitted":
            return
        if reason == "submitted":
            self._closed = True
        self._journal.write(
            "episode_end", reason=reason, submitted=self._submitted, best_id=self._best_id,
            best_internal_cost=self._best_cost(),
            submitted_cost=self._records[self._submitted].cost if self._submitted else None,
            evaluations_used=self._budget - self._remaining,
        )

    # --- вспомогательные ---
    def _journal_solution(self, rec: Record) -> dict[str, Any]:
        ev = rec.result.evaluation
        return {"solution_id": rec.sid, "solution": rec.result.solution.to_json(self._inst),
                "internal_cost": rec.cost, "costs": ev.costs, "violations": ev.violations,
                "nursing_proven": rec.result.proven}

    def _best_cost(self) -> int | None:
        return self._records[self._best_id].cost if self._best_id else None

    def _need_keys(self, args: dict[str, Any], allowed: set[str], required: set[str] = frozenset()) -> None:
        extra = set(args) - allowed
        if extra:
            raise ToolFailure(f"Лишние аргументы: {sorted(extra)}.")
        missing = set(required) - set(args)
        if missing:
            raise ToolFailure(f"Не хватает аргументов: {sorted(missing)}.")

    def _resolve(self, name: Any) -> Record:
        if name == "current":
            return self._records[self._current_id]
        if name == "best":
            return self._records[self._best_id or START_ID]
        rec = self._records.get(name) if type(name) is str else None
        if rec is None:
            raise ToolFailure("Нет такого решения: current, best, start или id из history.")
        return rec

    def _assignment_rows(self, plan: Patients) -> list[list[Any]]:
        inst = self._inst
        rows = []
        for p, patient in enumerate(inst.patients):
            if p in plan:
                day, room, theater = plan[p]
                rows.append([patient.id, day, inst.room_ids[room], inst.theater_ids[theater]])
            else:
                rows.append([patient.id, None, None, None])
        return rows

    def _breakdown(self, rec: Record) -> dict[str, Any]:
        ev = rec.result.evaluation
        return _table(["kind", "count", "weight", "sum"],
                      [[k, ev.costs[k], self._inst.weights[i], ev.weighted[k]] for i, k in enumerate(COSTS)])

    def _source_rows(self, rec: Record, per_kind: int) -> tuple[list[list[Any]], int]:
        """Крупнейшие источники каждого вида, по убыванию штрафа; второе значение: штраф вне списка."""
        weight = dict(zip(COSTS, self._inst.weights))
        items = sorted(cost_items(self._inst, rec.result.solution),
                       key=lambda i: (-i.amount * weight[i.kind], COSTS.index(i.kind),
                                      -1 if i.day is None else i.day, i.where or "", i.who))
        taken: dict[str, int] = {}
        rows, rest = [], 0
        for item in items:
            value = item.amount * weight[item.kind]
            if value and taken.get(item.kind, 0) < per_kind:
                taken[item.kind] = taken.get(item.kind, 0) + 1
                rows.append([item.kind, item.day, item.where, " ".join(item.who), item.amount, value])
            else:
                rest += value
        return rows, rest

    def _violations(self, rec: Record, limit: int) -> dict[str, Any]:
        items: list[Item] = sorted(violation_items(self._inst, rec.result.solution),
                                   key=lambda i: (VIOLATIONS.index(i.kind), -1 if i.day is None else i.day,
                                                  i.where or "", i.who))
        counts = rec.result.evaluation.violations
        return {
            "violations_total": rec.result.evaluation.total_violations,
            "violations_by_kind": {k: v for k, v in counts.items() if v},
            "violations": _table(["kind", "day", "where", "who", "excess"],
                                 [[i.kind, i.day, i.where, " ".join(i.who), i.amount] for i in items[:limit]]),
            "violations_omitted": max(0, len(items) - limit),
        }

    # --- инструменты чтения ---
    def _get_problem(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, set())
        inst = self._inst
        start = self._records[START_ID]
        rooms = inst.room_ids
        return {
            "days": inst.days, "shifts": inst.shift_types, "skill_levels": inst.skill_levels,
            "age_groups": list(inst.data["age_groups"]),
            "weights": dict(zip(COSTS, inst.weights)),
            "rooms": _table(["room", "capacity"], [[r, c] for r, c in zip(rooms, inst.capacity)]),
            "theaters": _table(["theater", "minutes_by_day"],
                               [[t, m[:inst.days]] for t, m in zip(inst.theater_ids, inst.theater_time)]),
            "surgeons": _table(["surgeon", "minutes_by_day"],
                               [[s, m[:inst.days]] for s, m in zip(inst.surgeon_ids, inst.surgeon_time)]),
            "occupants": _table(["id", "room", "gender", "age", "los", "skill", "load"],
                                [[o.id, rooms[o.room], o.gender, o.age, o.los, _series(o.skill),
                                  _series(o.workload)] for o in inst.occupants]),
            "patients": _table(
                ["id", "mandatory", "release", "due", "los", "gender", "age", "surgeon", "minutes", "bad_rooms",
                 "skill", "load"],
                [[x.id, int(x.mandatory), x.release, inst.last_day(p), x.los, x.gender, x.age,
                  inst.surgeon_ids[x.surgeon], x.duration, " ".join(rooms[r] for r in sorted(x.incompatible)),
                  _series(x.skill), _series(x.workload)] for p, x in enumerate(inst.patients)]),
            "rules": RULES,
            "start": {"solution_id": START_ID, "feasible": start.feasible, "cost": start.cost,
                      "assignments": _table(["patient", "day", "room", "theater"],
                                            self._assignment_rows(start.plan))},
            "budget": {"total": self._budget, "used": self._budget - self._remaining, "remaining": self._remaining,
                       "rule": "Каждый вызов evaluate списывает 1, в том числе недопустимый и с неверными "
                               "аргументами. Чтение и старт бесплатны."},
        }

    def _get_nurses(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, set())
        inst = self._inst
        rows = [[n.id, n.skill, " ".join(f"{s // inst.per_day}.{s % inst.per_day}:{n.max_load[s]}"
                                          for s in sorted(set(n.shifts)))] for n in inst.nurses]
        return {"format": "shifts: день.номер_смены:предел_нагрузки", **_table(["nurse", "skill", "shifts"], rows)}

    def _get_plan(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"which"})
        rec = self._resolve(args.get("which", "best"))
        inst = self._inst
        cells: list[list[list[str]]] = [[[] for _ in range(inst.days)] for _ in inst.room_ids]
        theater = [[0] * inst.days for _ in inst.theater_ids]
        surgeon = [[0] * inst.days for _ in inst.surgeon_ids]
        for occ in inst.occupants:
            for d in range(occ.los):
                cells[occ.room][d].append(occ.id)
        for p, (day, room, t) in rec.plan.items():
            x = inst.patients[p]
            for d in range(day, min(inst.days, day + x.los)):
                cells[room][d].append(x.id)
            theater[t][day] += x.duration
            surgeon[x.surgeon][day] += x.duration
        payload: dict[str, Any] = {"solution_id": rec.sid, "feasible": rec.feasible, "cost": rec.cost}
        if rec.feasible:
            payload["breakdown"] = self._breakdown(rec)
        else:
            payload.update(self._violations(rec, PLAN_VIOLATION_ROWS))
        payload["assignments"] = _table(["patient", "day", "room", "theater"], self._assignment_rows(rec.plan))
        payload["rooms_by_day"] = _table(
            ["room", "capacity", "people_by_day"],
            [[r, c, [" ".join(day) for day in row]] for r, c, row in zip(inst.room_ids, inst.capacity, cells)])
        payload["theater_minutes_by_day"] = dict(zip(inst.theater_ids, theater))
        payload["surgeon_minutes_by_day"] = dict(zip(inst.surgeon_ids, surgeon))
        return payload

    def _history(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, set())
        return {**_table(["solution_id", "feasible", "cost"],
                         [[r.sid, r.feasible, r.cost] for r in self._records.values()]),
                "best_id": self._best_id, "budget_remaining": self._remaining}

    # --- оценка ---
    def _apply(self, base: Patients, changes: Any) -> Patients:
        inst = self._inst
        if type(changes) is not list or not changes:
            raise ToolFailure("changes: непустой список объектов {patient, day, room, theater} или {patient, skip}.")
        plan = dict(base)
        done: set[int] = set()
        for change in changes:
            if type(change) is not dict:
                raise ToolFailure("changes: каждый элемент это объект.")
            self._need_keys(change, {"patient", "day", "room", "theater", "skip"}, {"patient"})
            pid = change["patient"]
            p = inst.patient_index.get(pid) if type(pid) is str else None
            if p is None:
                raise ToolFailure(f"Неизвестный пациент: {pid!r}.")
            if p in done:
                raise ToolFailure(f"Пациент {pid} указан дважды.")
            done.add(p)
            fields = [k for k in ("day", "room", "theater") if k in change]
            skip = change.get("skip", False)
            if type(skip) is not bool:
                raise ToolFailure("skip: true или false.")
            if skip:
                if fields:
                    raise ToolFailure(f"{pid}: вместе со skip нельзя задавать day, room, theater.")
                plan.pop(p, None)
                continue
            if not fields:
                raise ToolFailure(f"{pid}: задай day, room, theater или skip: true.")
            if p not in plan and len(fields) < 3:
                raise ToolFailure(f"{pid} не принят в base: нужны все три поля day, room, theater.")
            day, room, theater = plan.get(p, (None, None, None))
            if "day" in change:
                day = change["day"]
                if type(day) is not int or not 0 <= day < inst.days:
                    raise ToolFailure(f"{pid}: day это целое от 0 до {inst.days - 1}.")
            if "room" in change:
                room = inst.room_index.get(change["room"]) if type(change["room"]) is str else None
                if room is None:
                    raise ToolFailure(f"{pid}: неизвестная палата {change['room']!r}.")
            if "theater" in change:
                name = change["theater"]
                theater = inst.theater_index.get(name) if type(name) is str else None
                if theater is None:
                    raise ToolFailure(f"{pid}: неизвестная операционная {name!r}.")
            plan[p] = (day, room, theater)
        return dict(sorted(plan.items()))

    def _evaluate(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"base", "changes"}, {"changes"})
        base = self._resolve(args.get("base", "best"))
        plan = self._apply(base.plan, args["changes"])
        started = perf_counter()
        rec = Record(f"sol{len(self._records)}", plan, evaluate_plan(self._inst, plan))
        seconds = round(perf_counter() - started, 6)
        best_before = self._best_cost()
        self._records[rec.sid] = rec
        self._current_id = rec.sid
        if rec.feasible and (best_before is None or rec.cost < best_before):
            self._best_id = rec.sid
        self._extra = {**self._journal_solution(rec), "base_id": base.sid, "eval_seconds": seconds}
        return self._answer(rec, base, best_before)

    def _answer(self, rec: Record, base: Record, best_before: int | None) -> dict[str, Any]:
        """Ответ evaluate не длиннее MAX_ANSWER: при нужде списки источников и нарушений укорачиваются."""
        head: dict[str, Any] = {"solution_id": rec.sid, "base": base.sid, "feasible": rec.feasible}
        tail = {"best_id": self._best_id, "best_cost": self._best_cost(), "budget_remaining": self._remaining}
        if rec.feasible:
            head["cost"] = rec.cost
            head["vs_base"] = None if base.cost is None else rec.cost - base.cost
            head["vs_best"] = None if best_before is None else rec.cost - best_before
            per_kind = SOURCES_PER_KIND
            while True:
                rows, rest = self._source_rows(rec, per_kind)
                payload = {**head, **tail, "breakdown": self._breakdown(rec),
                           "sources": _table(["kind", "day", "where", "who", "count", "sum"], rows),
                           "sources_rest_sum": rest}
                if _size(payload) <= MAX_ANSWER or per_kind == 1:
                    return payload
                per_kind -= 1
        limit = MAX_VIOLATION_ROWS
        while True:
            payload = {**head, **tail, **self._violations(rec, limit)}
            if _size(payload) <= MAX_ANSWER or limit <= 5:
                return payload
            limit -= 5

    def _submit(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"solution_id"}, {"solution_id"})
        sid = args["solution_id"]
        rec = self._records.get(sid) if type(sid) is str else None
        if rec is None:
            raise ToolFailure("solution_id: такого решения нет (start или id из history).")
        if not rec.feasible:
            raise ToolFailure("Можно сдать только допустимое решение.")
        self._submitted = sid
        return {"submitted": sid, "cost": rec.cost, "episode": "closed"}


def load_instance(canon: Path) -> Instance:
    from dtllm.tasks.ihtc.canon.convert import from_canon, load_canon

    return Instance(from_canon(load_canon(Path(canon))))


def load_episode(canon: Path, *, budget: int, journal: Journal | None) -> Episode:
    import hashlib

    info = {"canon_sha256": hashlib.sha256(Path(canon).read_bytes()).hexdigest(), "canon_path": str(canon)}
    return Episode(load_instance(canon), budget=budget, journal=journal, canon_info=info)
