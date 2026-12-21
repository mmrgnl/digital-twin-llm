"""Логика эпизода MCP-сервера цепей: состояние, бюджет, инструменты (без транспорта MCP).

Бюджет K считает вызовы `evaluate` и `evaluate_patch`: списывается каждый вызов, в том числе
недопустимое решение, неверные аргументы и невалидная схема. После исчерпания вызов
возвращает ошибку «бюджет исчерпан» (журналируется, не списывает). После `submit` эпизод
закрыт: любой инструмент возвращает ошибку.

Агенту никогда не отдаются `source`, `chain_id`, путь и имя файла, а также любые поля о
происхождении экземпляра: `Stage` содержит только параметры самой цепи.
"""

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

from dtllm.tasks.gsm.baselines import common_start
from dtllm.tasks.gsm.canon.load import Chain, Stage
from dtllm.tasks.gsm.model.derived import compute_derived
from dtllm.tasks.gsm.model.evaluate import MODELS, evaluate

from .journal import Journal, normalize
from .tools import COST_INFO_MODES, DEFAULT_PAGE, MAX_PAGE, ToolDef, tool_defs

TOL = 1e-9
MAX_VIOLATIONS = 200
SUMMARY_IDS = 50
MAX_EDGES = 2000

# Режим cost_info (A-v2): full — как в A-v1 (формула и коэффициенты видны); form — стоимость описана как сумма
# скрытых неотрицательных весов на sqrt(tau); hidden — стоимость описана как неизвестная функция решения.
# В form и hidden инструменты чтения не отдают ничего, из чего вычисляется стоимость.
RAW_FIELDS = (
    "stage_time", "stage_cost", "avg_demand", "std_dev_demand", "service_level",
    "max_service_time", "rel_depth", "stage_time_std",
)


class ToolFailure(Exception):
    """Ошибка инструмента: текст возвращается агенту."""


def _is_int(value: Any) -> bool:
    return type(value) is int


class Episode:
    def __init__(
        self, chain: Chain, *, model: str = "moncayo", feedback: bool = True, tools: str = "graph",
        budget: int = 100, journal: Journal | None = None, canon_info: Mapping[str, Any] | None = None,
        cost_info: str = "full",
    ) -> None:
        if model not in MODELS:
            raise ValueError(f"--model: moncayo или corrected, получено {model!r}.")
        if not _is_int(budget) or budget <= 0:
            raise ValueError("--budget: положительное целое.")
        if cost_info not in COST_INFO_MODES:
            raise ValueError(f"--cost-info: full, form или hidden, получено {cost_info!r}.")
        if cost_info != "full" and not feedback:
            raise ValueError("--cost-info form/hidden требует --feedback on (стоимость известна только по ответам сервера).")
        self._cost_info = cost_info
        self._chain = chain
        self._model = model
        self._feedback = feedback
        self._tools_mode = tools
        self._budget = budget
        self._remaining = budget
        self._journal = journal or Journal(None)
        self._derived = compute_derived(chain, MODELS[model])
        self._ids = [s.id for s in chain.stages]
        self._preds: dict[str, list[str]] = {i: [] for i in self._ids}
        self._succs: dict[str, list[str]] = {i: [] for i in self._ids}
        for a, b in chain.arcs:
            self._succs[a].append(b)
            self._preds[b].append(a)
        start = common_start(chain, model)
        self._start = {"S": dict(start["S"]), "SI": dict(start["SI"])}
        self._work = {"S": dict(start["S"]), "SI": dict(start["SI"])}
        self._work_id: str | None = None
        self._solutions: dict[str, dict[str, Any]] = {}
        self._best_id: str | None = None
        self._last_feasible: str | None = None
        self._submitted: str | None = None
        self._closed = False
        self._extra: dict[str, Any] = {}
        self._defs: dict[str, ToolDef] = {t.name: t for t in tool_defs(tools, cost_info)}
        self._handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "get_summary": self._get_summary, "list_stages": self._list_stages,
            "get_stage": self._get_stage, "get_neighbors": self._get_neighbors,
            "get_subgraph": self._get_subgraph, "get_instance": self._get_instance,
            "get_current": self._get_current, "reset": self._reset, "best_so_far": self._best_so_far,
            "evaluate": self._evaluate, "evaluate_patch": self._evaluate_patch, "submit": self._submit,
        }
        extra_start = {"cost_info": cost_info} if cost_info != "full" else {}
        self._journal.write(
            "episode_start", tools=tools, model=model, feedback=feedback, budget=budget,
            n_stages=len(self._ids), n_arcs=len(chain.arcs), **extra_start, **dict(canon_info or {}),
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
        """Итог эпизода в журнал (один раз)."""
        if self._closed and reason != "submitted":
            return
        if reason == "submitted":
            self._closed = True
        best = self._solutions.get(self._best_id) if self._best_id else None
        self._journal.write(
            "episode_end", reason=reason, submitted=self._submitted, best_id=self._best_id,
            best_internal_cost=best["cost"] if best else None,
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
        return {"total": len(items), "offset": offset, "limit": limit,
                "items": items[offset:offset + limit]}

    def _stage_id(self, args: dict[str, Any], key: str = "id") -> str:
        value = args.get(key)
        if type(value) is not str:
            raise ToolFailure(f"{key}: строка.")
        if value not in self._chain.index:
            raise ToolFailure(f"Неизвестная стадия: {value!r}.")
        return value

    def _ranges(self, st: Stage) -> tuple[list[int], list[int] | None]:
        max_time = self._derived.max_time[st.id]
        s_hi = math.floor(max_time + TOL)
        if not self._succs[st.id]:
            s_hi = min(s_hi, math.floor(st.max_service_time + TOL))
        s_range = [0, max(s_hi, 0)]
        if not self._preds[st.id]:
            return s_range, None
        return s_range, [0, max(math.floor(max_time - st.stage_time + TOL), 0)]

    def _stage_record(self, st: Stage) -> dict[str, Any]:
        max_time = self._derived.max_time[st.id]
        s_range, si_range = self._ranges(st)
        has_pred = bool(self._preds[st.id])
        if self._cost_info != "full":
            # только то, что нужно для ограничений; без параметров стоимости и без границы модели оценки
            return {
                "id": st.id, "stage_time": st.stage_time, "max_service_time": st.max_service_time,
                "rel_depth": st.rel_depth, "max_time": max_time, "S_range": s_range, "SI_range": si_range,
                "is_source": not has_pred, "is_sink": not self._succs[st.id],
                "n_predecessors": len(self._preds[st.id]), "n_successors": len(self._succs[st.id]),
            }
        record: dict[str, Any] = {"id": st.id}
        record.update({f: getattr(st, f) for f in RAW_FIELDS})
        record.update({
            "max_time": max_time, "coef": self._derived.coef[st.id],
            "S_range": s_range, "SI_range": si_range,
            "tau_max": (max_time - st.stage_time) if self._model == "moncayo" and has_pred else None,
            "is_source": not has_pred, "is_sink": not self._succs[st.id],
            "n_predecessors": len(self._preds[st.id]), "n_successors": len(self._succs[st.id]),
        })
        return record

    def _model_text(self) -> dict[str, Any]:
        constraints = [
            "S_j и SI_j целые; 0 <= S_j <= floor(max_time_j); 0 <= SI_j <= floor(max_time_j - T_j); у источников SI_j = 0.",
            "tau_j = SI_j + T_j - S_j >= 0.",
            "На каждой дуге i -> j: S_i <= SI_j.",
            "У стадий без преемников: S_j <= max_service_time_j.",
        ]
        if self._cost_info != "full":
            # граница модели оценки (moncayo) не раскрывается: она проявляется только нарушением при evaluate
            cost_text = (
                "Стоимость — неизвестная функция решения (S, SI): её значение для допустимого решения возвращает "
                "сервер при evaluate и evaluate_patch; чем меньше, тем лучше. Параметры, из которых она "
                "вычисляется, не раскрываются."
                if self._cost_info == "hidden" else
                "Стоимость — сумма по стадиям w_j * sqrt(tau_j) со скрытыми неотрицательными весами w_j; веса не "
                "раскрываются, значение стоимости допустимого решения возвращает сервер при evaluate и "
                "evaluate_patch; чем меньше, тем лучше.")
            return {
                "cost": cost_text,
                "variables": "Для каждой стадии j: S_j (срок исходящего обслуживания) и SI_j (срок входящего).",
                "max_time": "max_time_j = T_j + max(max_time_i по предшественникам i); у источников max_time_j = T_j.",
                "constraints": constraints,
            }
        if self._model == "moncayo":
            constraints.append(
                "Граница сети: tau_j <= max_time_j - T_j у стадий с предшественниками.")
        return {
            "cost": "Стоимость = сумма по стадиям coef_j * sqrt(tau_j); coef_j дан в get_stage / get_instance.",
            "variables": "Для каждой стадии j: S_j (срок исходящего обслуживания) и SI_j (срок входящего).",
            "max_time": "max_time_j = T_j + max(max_time_i по предшественникам i); у источников max_time_j = T_j.",
            "constraints": constraints,
            "constraint_mode": "bounded_tau" if self._model == "moncayo" else "free_tau",
        }

    # --- инструменты чтения ---
    def _get_summary(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, set())
        sources = [i for i in self._ids if not self._preds[i]]
        sinks = [i for i in self._ids if not self._succs[i]]
        return {
            "n_stages": len(self._ids), "n_arcs": len(self._chain.arcs),
            "n_sources": len(sources), "n_sinks": len(sinks),
            "sources": sources[:SUMMARY_IDS], "sinks": sinks[:SUMMARY_IDS],
            "ids_truncated": len(sources) > SUMMARY_IDS or len(sinks) > SUMMARY_IDS,
            "model": self._model_text(),
            "feedback": "cost" if self._feedback else "feasibility_only",
            "feedback_note": (
                "evaluate возвращает стоимость допустимого решения; недопустимое — список нарушений без стоимости."
                if self._feedback else
                "evaluate возвращает только допустимо/нет."),
            "budget": {"total": self._budget, "used": self._budget - self._remaining,
                       "remaining": self._remaining,
                       "rule": "Каждый вызов evaluate и evaluate_patch списывает 1, в том числе недопустимые и с неверными аргументами."},
            "tools_mode": self._tools_mode,
        }

    def _list_stages(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"only", "min_depth", "max_depth", "id_prefix", "offset", "limit"})
        only, lo, hi, prefix = args.get("only"), args.get("min_depth"), args.get("max_depth"), args.get("id_prefix")
        if only not in (None, "source", "sink"):
            raise ToolFailure("only: source или sink.")
        for key, value in (("min_depth", lo), ("max_depth", hi)):
            if value is not None and not _is_int(value):
                raise ToolFailure(f"{key}: целое.")
        if prefix is not None and type(prefix) is not str:
            raise ToolFailure("id_prefix: строка.")
        items = []
        for st in self._chain.stages:
            if only == "source" and self._preds[st.id]:
                continue
            if only == "sink" and self._succs[st.id]:
                continue
            if lo is not None and st.rel_depth < lo or hi is not None and st.rel_depth > hi:
                continue
            if prefix is not None and not st.id.startswith(prefix):
                continue
            items.append({"id": st.id, "rel_depth": st.rel_depth, "is_source": not self._preds[st.id],
                          "is_sink": not self._succs[st.id]})
        return self._page(items, args)

    def _get_stage(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"id"}, {"id"})
        return self._stage_record(self._chain.stage(self._stage_id(args)))

    def _get_neighbors(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"id"}, {"id"})
        sid = self._stage_id(args)
        return {"id": sid, "predecessors": list(self._preds[sid]), "successors": list(self._succs[sid])}

    def _get_subgraph(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"id", "depth", "limit"}, {"id"})
        sid = self._stage_id(args)
        depth, limit = args.get("depth", 1), args.get("limit", 50)
        if not _is_int(depth) or not 1 <= depth <= 3:
            raise ToolFailure("depth: целое от 1 до 3.")
        if not _is_int(limit) or limit < 1:
            raise ToolFailure("limit: целое >= 1.")
        limit = min(limit, MAX_PAGE)
        dist = {sid: 0}
        frontier, truncated = [sid], False
        for d in range(1, depth + 1):
            nxt: list[str] = []
            for v in frontier:
                for w in self._preds[v] + self._succs[v]:
                    if w in dist:
                        continue
                    if len(dist) >= limit:
                        truncated = True
                        continue
                    dist[w] = d
                    nxt.append(w)
            frontier = nxt
        edges = [[a, b] for a, b in self._chain.arcs if a in dist and b in dist]
        edges_truncated = len(edges) > MAX_EDGES
        return {
            "center": sid, "depth": depth,
            "nodes": [{"id": v, "distance": d} for v, d in dist.items()],
            "edges": edges[:MAX_EDGES], "truncated": truncated or edges_truncated,
        }

    def _get_instance(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"offset", "limit"})
        offset, limit = self._page_args(args)
        n_stages = len(self._ids)
        total = n_stages + len(self._chain.arcs)
        items: list[dict[str, Any]] = []
        for k in range(offset, min(offset + limit, total)):
            if k < n_stages:
                items.append({"type": "stage", **self._stage_record(self._chain.stages[k])})
            else:
                a, b = self._chain.arcs[k - n_stages]
                items.append({"type": "arc", "from": a, "to": b})
        return {"total": total, "n_stages": n_stages, "offset": offset, "limit": limit, "items": items}

    def _get_current(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"offset", "limit"})
        rows = [{"id": i, "S": self._work["S"].get(i), "SI": self._work["SI"].get(i)} for i in self._ids]
        page = self._page(rows, args)
        page["solution_id"] = self._work_id
        return page

    def _reset(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, set())
        self._work = {"S": dict(self._start["S"]), "SI": dict(self._start["SI"])}
        self._work_id = None
        return {"reset": True, "note": "Рабочее решение возвращено к общему старту (не оценено)."}

    def _best_so_far(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, set())
        if self._feedback:
            sol = self._solutions.get(self._best_id) if self._best_id else None
            return {"solution_id": self._best_id, "cost": sol["cost"] if sol else None, "basis": "best"}
        # без обратной связи «лучшее» выдало бы порядок стоимостей: отдаём последнее допустимое
        return {"solution_id": self._last_feasible, "basis": "last_feasible"}

    # --- оценка ---
    def _check_map(self, value: Any, name: str) -> dict[str, int]:
        if type(value) is not dict:
            raise ToolFailure(f"{name}: объект {{id стадии: целое}}.")
        for key, v in value.items():
            if type(key) is not str or not _is_int(v):
                raise ToolFailure(f"{name}: значения должны быть целыми числами (стадия {key!r}).")
        return dict(value)

    def _record(self, solution: dict[str, dict[str, int]]) -> dict[str, Any]:
        result = evaluate(self._chain, solution, self._model, self._derived)
        sid = f"sol{len(self._solutions) + 1}"
        cost = result.cost if result.feasible else None
        self._solutions[sid] = {"feasible": result.feasible, "cost": cost}
        self._work = {"S": dict(solution["S"]), "SI": dict(solution["SI"])}
        self._work_id = sid
        if result.feasible:
            self._last_feasible = sid
            best = self._solutions.get(self._best_id) if self._best_id else None
            if best is None or cost < best["cost"] - 1e-9 * max(1.0, abs(best["cost"])):
                self._best_id = sid
        self._extra = {"solution_id": sid, "solution": solution, "internal_cost": cost,
                       "violations_total": len(result.violations)}
        payload: dict[str, Any] = {"solution_id": sid, "feasible": result.feasible}
        if result.feasible and self._feedback:
            payload["cost"] = cost
        if not result.feasible and self._feedback:
            payload["violations_total"] = len(result.violations)
            payload["violations"] = [
                {k: v for k, v in viol.items()} for viol in result.violations[:MAX_VIOLATIONS]
            ]
            payload["violations_truncated"] = len(result.violations) > MAX_VIOLATIONS
        return payload

    def _evaluate(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"S", "SI"}, {"S", "SI"})
        solution = {"S": self._check_map(args["S"], "S"), "SI": self._check_map(args["SI"], "SI")}
        return self._record(solution)

    def _evaluate_patch(self, args: dict[str, Any]) -> dict[str, Any]:
        self._need_keys(args, {"changes"}, {"changes"})
        changes = args["changes"]
        if type(changes) is not dict or not changes:
            raise ToolFailure("changes: непустой объект {id стадии: {S, SI}}.")
        solution = {"S": dict(self._work["S"]), "SI": dict(self._work["SI"])}
        for sid, change in changes.items():
            if sid not in self._chain.index:
                raise ToolFailure(f"Неизвестная стадия: {sid!r}.")
            if type(change) is not dict or not change or set(change) - {"S", "SI"}:
                raise ToolFailure(f"changes[{sid!r}]: объект с ключами S и/или SI.")
            for key, v in change.items():
                if not _is_int(v):
                    raise ToolFailure(f"changes[{sid!r}][{key}]: целое.")
                solution[key][sid] = v
        return self._record(solution)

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


def load_episode(
    canon: Path, *, model: str, feedback: bool, tools: str, budget: int, journal: Journal | None,
    cost_info: str = "full",
) -> Episode:
    import hashlib

    from dtllm.tasks.gsm.canon.load import load_chain_file

    data = Path(canon).read_bytes()
    chain = load_chain_file(Path(canon))
    info = {"canon_sha256": hashlib.sha256(data).hexdigest(), "canon_path": str(canon)}
    return Episode(chain, model=model, feedback=feedback, tools=tools, budget=budget,
                   journal=journal, canon_info=info, cost_info=cost_info)
