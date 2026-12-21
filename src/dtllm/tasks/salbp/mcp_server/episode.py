"""Логика эпизода MCP-сервера SALBP-1: состояние, бюджет, инструменты (без транспорта MCP).

Бюджет K считает вызовы `evaluate` и `evaluate_patch`: списывается каждый вызов, в том числе недопустимое
решение, неверные аргументы. После исчерпания вызов возвращает ошибку «бюджет исчерпан» (журналируется, не
списывает). После `submit` эпизод закрыт: любой инструмент возвращает ошибку.

Агенту никогда не отдаются `source`, `set`, `name`, `instance_id`, путь и имя файла. Нижняя граница числа
станций (LB1 и др.) агенту не показывается; он может посчитать её сам из сводки (суммарное время и такт).
Серверу недоступны эталон и разбиение: канон читается из одного файла.
"""

from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

from dtllm.tasks.salbp.canon.load import Instance
from dtllm.tasks.salbp.model.evaluate import evaluate
from dtllm.tasks.salbp.model.graph import ancestor_masks, descendant_masks, earliest_stations, mask_time
from dtllm.tasks.salbp.model.start import common_start

from .journal import Journal, normalize
from .tools import DEFAULT_PAGE, MAX_PAGE, ToolDef, tool_defs

MAX_VIOLATIONS = 200
SUMMARY_IDS = 50
MAX_EDGES = 2000


class ToolFailure(Exception):
    """Ошибка инструмента: текст возвращается агенту."""


def _is_int(value: Any) -> bool:
    return type(value) is int


class Episode:
    def __init__(
        self, inst: Instance, *, feedback: bool = True, tools: str = "graph", budget: int = 100,
        journal: Journal | None = None, canon_info: dict[str, Any] | None = None,
    ) -> None:
        if not _is_int(budget) or budget <= 0:
            raise ValueError("--budget: положительное целое.")
        self._inst = inst
        self._feedback = feedback
        self._tools_mode = tools
        self._budget = budget
        self._remaining = budget
        self._journal = journal or Journal(None)
        n = inst.n
        self._ids = list(range(1, n + 1))
        anc, desc = ancestor_masks(inst), descendant_masks(inst)
        self._n_anc = [bin(m).count("1") for m in anc]
        self._n_desc = [bin(m).count("1") for m in desc]
        self._earliest = earliest_stations(inst)
        self._weight = [inst.times[j] + mask_time(inst.times, desc[j]) for j in range(n)]
        self._start = common_start(inst)
        self._work = dict(self._start)
        self._work_id: str | None = None
        self._solutions: dict[str, dict[str, Any]] = {}
        self._best_id: str | None = None
        self._last_feasible: str | None = None
        self._submitted: str | None = None
        self._closed = False
        self._extra: dict[str, Any] = {}
        self._defs: dict[str, ToolDef] = {t.name: t for t in tool_defs(tools)}
        self._handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "get_summary": self._get_summary, "list_tasks": self._list_tasks, "get_task": self._get_task,
            "get_neighbors": self._get_neighbors, "get_subgraph": self._get_subgraph,
            "get_instance": self._get_instance, "get_current": self._get_current, "reset": self._reset,
            "best_so_far": self._best_so_far, "evaluate": self._evaluate, "evaluate_patch": self._evaluate_patch,
            "submit": self._submit,
        }
        self._journal.write("episode_start", tools=tools, feedback=feedback, budget=budget, n_tasks=n,
                            n_edges=len(inst.edges), **dict(canon_info or {}))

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

    def best_solution(self) -> tuple[int | None, dict[int, int] | None]:
        """Лучшее допустимое решение (число станций, назначение) для оркестратора, не для агента."""
        sol = self._solutions.get(self._best_id) if self._best_id else None
        return (sol["n_stations"], dict(sol["assignment"])) if sol else (None, None)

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
        best = self._solutions.get(self._best_id) if self._best_id else None
        self._journal.write(
            "episode_end", reason=reason, submitted=self._submitted, best_id=self._best_id,
            best_internal_cost=best["n_stations"] if best else None,
            evaluations_used=self._budget - self._remaining,
        )

    # --- вспомогательные ---
    def _need_keys(self, args: dict[str, Any], allowed: set[str], required: frozenset[str] | set[str] = frozenset()) -> None:
        extra = set(args) - allowed
        if extra:
            raise ToolFailure(f"Лишние аргументы: {sorted(extra)}.")
        missing = set(required) - set(args)
        if missing:
            raise ToolFailure(f"Не хватает аргументов: {sorted(missing)}.")

    def _page_args(self, args: dict[str, Any]) -> tuple[int, int]:
        offset, limit = args.get("offset", 0), args.get("limit", DEFAULT_PAGE)
        if not _is_int(offset) or offset < 0:
            raise ToolFailure("offset: целое >= 0.")
        if not _is_int(limit) or limit < 1:
            raise ToolFailure("limit: целое >= 1.")
        return offset, min(limit, MAX_PAGE)

    def _page(self, items: list[Any], args: dict[str, Any]) -> dict[str, Any]:
        offset, limit = self._page_args(args)
        return {"total": len(items), "offset": offset, "limit": limit, "items": items[offset:offset + limit]}

    def _task_id(self, args: dict[str, Any], key: str = "id") -> int:
        value = args.get(key)
        if not _is_int(value):
            raise ToolFailure(f"{key}: целое число (id задачи).")
        if not 1 <= value <= self._inst.n:
            raise ToolFailure(f"Неизвестная задача: {value!r}.")
        return value

    def _task_record(self, v: int) -> dict[str, Any]:
        inst = self._inst
        return {
            "id": v, "time": inst.times[v - 1], "predecessors": list(inst.preds[v - 1]),
            "successors": list(inst.succs[v - 1]), "n_all_predecessors": self._n_anc[v - 1],
            "n_all_successors": self._n_desc[v - 1], "earliest_station": self._earliest[v - 1],
            "positional_weight": self._weight[v - 1],
            "is_source": not inst.preds[v - 1], "is_sink": not inst.succs[v - 1],
        }

    def _model_text(self) -> dict[str, Any]:
        return {
            "objective": "Минимизировать число станций m: наибольший номер станции, на которую назначена хотя бы "
                         "одна задача (пустые промежуточные станции считаются).",
            "variables": "Для каждой задачи i номер станции station_i (целое >= 1).",
            "constraints": [
                "Каждая задача назначена ровно на одну станцию.",
                "Для каждого ребра i -> j: station_i <= station_j (предшественник не позже преемника; на одной станции можно).",
                "Для каждой станции k: сумма времён назначенных на неё задач не больше времени такта.",
            ],
        }

    # --- инструменты чтения ---
    def _get_summary(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, set())
        inst = self._inst
        sources = [v for v in self._ids if not inst.preds[v - 1]]
        sinks = [v for v in self._ids if not inst.succs[v - 1]]
        return {
            "n_tasks": inst.n, "n_edges": len(inst.edges), "cycle_time": inst.cycle_time,
            "total_task_time": inst.total_time, "max_task_time": max(inst.times),
            "n_sources": len(sources), "n_sinks": len(sinks),
            "sources": sources[:SUMMARY_IDS], "sinks": sinks[:SUMMARY_IDS],
            "ids_truncated": len(sources) > SUMMARY_IDS or len(sinks) > SUMMARY_IDS,
            "model": self._model_text(),
            "feedback": "n_stations" if self._feedback else "feasibility_only",
            "feedback_note": (
                "evaluate возвращает число станций, загрузки станций и простой допустимого решения; недопустимое: "
                "список нарушений без числа станций." if self._feedback else "evaluate возвращает только допустимо/нет."),
            "budget": {"total": self._budget, "used": self._budget - self._remaining,
                       "remaining": self._remaining,
                       "rule": "Каждый вызов evaluate и evaluate_patch списывает 1, в том числе недопустимые и с неверными аргументами."},
            "tools_mode": self._tools_mode,
        }

    def _list_tasks(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"only", "min_time", "max_time", "offset", "limit"})
        only, lo, hi = args.get("only"), args.get("min_time"), args.get("max_time")
        if only not in (None, "source", "sink"):
            raise ToolFailure("only: source или sink.")
        for key, value in (("min_time", lo), ("max_time", hi)):
            if value is not None and not _is_int(value):
                raise ToolFailure(f"{key}: целое.")
        inst = self._inst
        items = []
        for v in self._ids:
            if only == "source" and inst.preds[v - 1] or only == "sink" and inst.succs[v - 1]:
                continue
            t = inst.times[v - 1]
            if lo is not None and t < lo or hi is not None and t > hi:
                continue
            items.append({"id": v, "time": t, "is_source": not inst.preds[v - 1], "is_sink": not inst.succs[v - 1]})
        return self._page(items, args)

    def _get_task(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"id"}, {"id"})
        return self._task_record(self._task_id(args))

    def _get_neighbors(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"id"}, {"id"})
        v = self._task_id(args)
        return {"id": v, "predecessors": list(self._inst.preds[v - 1]), "successors": list(self._inst.succs[v - 1])}

    def _get_subgraph(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"id", "depth", "limit"}, {"id"})
        v0 = self._task_id(args)
        depth, limit = args.get("depth", 1), args.get("limit", 50)
        if not _is_int(depth) or not 1 <= depth <= 3:
            raise ToolFailure("depth: целое от 1 до 3.")
        if not _is_int(limit) or limit < 1:
            raise ToolFailure("limit: целое >= 1.")
        limit = min(limit, MAX_PAGE)
        inst = self._inst
        dist = {v0: 0}
        frontier, truncated = [v0], False
        for d in range(1, depth + 1):
            nxt: list[int] = []
            for v in frontier:
                for w in list(inst.preds[v - 1]) + list(inst.succs[v - 1]):
                    if w in dist:
                        continue
                    if len(dist) >= limit:
                        truncated = True
                        continue
                    dist[w] = d
                    nxt.append(w)
            frontier = nxt
        edges = [[a, b] for a, b in inst.edges if a in dist and b in dist]
        return {
            "center": v0, "depth": depth,
            "nodes": [{"id": v, "distance": d, "time": inst.times[v - 1]} for v, d in dist.items()],
            "edges": edges[:MAX_EDGES], "truncated": truncated or len(edges) > MAX_EDGES,
        }

    def _get_instance(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"offset", "limit"})
        offset, limit = self._page_args(args)
        inst = self._inst
        total = inst.n + len(inst.edges)
        items: list[dict[str, Any]] = []
        for k in range(offset, min(offset + limit, total)):
            if k < inst.n:
                items.append({"type": "task", **self._task_record(k + 1)})
            else:
                a, b = inst.edges[k - inst.n]
                items.append({"type": "edge", "from": a, "to": b})
        return {"total": total, "n_tasks": inst.n, "offset": offset, "limit": limit, "items": items}

    def _get_current(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"offset", "limit"})
        page = self._page([{"id": v, "station": self._work.get(v)} for v in self._ids], args)
        page["solution_id"] = self._work_id
        return page

    def _reset(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, set())
        self._work = dict(self._start)
        self._work_id = None
        return {"reset": True, "note": "Рабочее решение возвращено к общему старту (не оценено)."}

    def _best_so_far(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, set())
        if self._feedback:
            sol = self._solutions.get(self._best_id) if self._best_id else None
            return {"solution_id": self._best_id, "n_stations": sol["n_stations"] if sol else None, "basis": "best"}
        # без обратной связи «лучшее» выдало бы порядок качества решений: отдаём последнее допустимое
        return {"solution_id": self._last_feasible, "basis": "last_feasible"}

    # --- оценка ---
    def _parse_map(self, value: Any, name: str) -> dict[int, int]:
        if type(value) is not dict:
            raise ToolFailure(f"{name}: объект {{id задачи: номер станции}}.")
        out: dict[int, int] = {}
        for key, v in value.items():
            if type(key) is not str or not key.isdecimal() or not _is_int(v):
                raise ToolFailure(f"{name}: ключ id задачи (целое), значение номер станции (целое); ошибка в {key!r}.")
            out[int(key)] = v
        return out

    def _record(self, assignment: dict[int, int]) -> dict[str, Any]:
        result = evaluate(self._inst, assignment)
        sid = f"sol{len(self._solutions) + 1}"
        n_st = result.n_stations if result.feasible else None
        self._solutions[sid] = {"feasible": result.feasible, "n_stations": n_st,
                                "assignment": dict(assignment) if result.feasible else None}
        self._work = {v: assignment[v] for v in self._ids if v in assignment} or dict(self._work)
        self._work_id = sid
        if result.feasible:
            self._last_feasible = sid
            best = self._solutions.get(self._best_id) if self._best_id else None
            if best is None or n_st < best["n_stations"]:
                self._best_id = sid
        self._extra = {"solution_id": sid, "solution": {str(k): v for k, v in sorted(assignment.items())},
                       "internal_cost": n_st, "violations_total": len(result.violations)}
        payload: dict[str, Any] = {"solution_id": sid, "feasible": result.feasible}
        if result.feasible and self._feedback:
            payload["n_stations"] = n_st
            payload["station_loads"] = list(result.loads)
            payload["idle_time"] = result.idle_time
        if not result.feasible and self._feedback:
            payload["violations_total"] = len(result.violations)
            payload["violations"] = [v.to_dict() for v in result.violations[:MAX_VIOLATIONS]]
            payload["violations_truncated"] = len(result.violations) > MAX_VIOLATIONS
        return payload

    def _evaluate(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"assignment"}, {"assignment"})
        return self._record(self._parse_map(args["assignment"], "assignment"))

    def _evaluate_patch(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"changes"}, {"changes"})
        changes = args["changes"]
        if type(changes) is not dict or not changes:
            raise ToolFailure("changes: непустой объект {id задачи: станция}.")
        parsed = self._parse_map(changes, "changes")
        for v in parsed:
            if not 1 <= v <= self._inst.n:
                raise ToolFailure(f"Неизвестная задача: {v!r}.")
        merged = dict(self._work)
        merged.update(parsed)
        return self._record(merged)

    def _submit(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"solution_id"}, {"solution_id"})
        sid = args["solution_id"]
        sol = self._solutions.get(sid) if type(sid) is str else None
        if sol is None:
            raise ToolFailure("solution_id: такого оценённого решения нет.")
        if not sol["feasible"]:
            raise ToolFailure("Можно сдать только допустимое решение.")
        self._submitted = sid
        return {"submitted": sid, "episode": "closed"}


def load_episode(canon: Path, *, feedback: bool, tools: str, budget: int, journal: Journal | None) -> Episode:
    import hashlib

    from dtllm.tasks.salbp.canon.load import load_instance

    data = Path(canon).read_bytes()
    inst = load_instance(Path(canon))
    info = {"canon_sha256": hashlib.sha256(data).hexdigest(), "canon_path": str(canon)}
    return Episode(inst, feedback=feedback, tools=tools, budget=budget, journal=journal, canon_info=info)
