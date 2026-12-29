"""План прогона C: YAML в experiments/ihtc/, проверка и каталоги прогона.

```yaml
version: 1
note: произвольная пометка
template: agent_shell_c1         # необязательно
audit_rule: v3                   # необязательно: v3 (по умолчанию) | v2
wave: v1                         # необязательно: v1 (по умолчанию) | v2 (свежие задачи, <closed C>/v2/; только part: test)
items:
  - name: pilot                  # метка (необязательно)
    part: tune                   # tune | validation | test
    units: all                   # all | список id единиц (только открытые части)
    agent_models: [haiku, sonnet]
    repeats: 1                   # повторы на единицу
    budget_k: 30                 # K вызовов evaluate
    baselines: {methods: [local_search, simulated_annealing], seeds: 3}   # для runs.baselines
    harness: {min_evaluations: 30, batch: true}   # необязательно; по умолчанию 0 и false (каркас c1)
```

Шаблон `agent_shell_c2` описывает пакетную оценку и минимум перед сдачей, поэтому требует у всех пунктов с
агентами `batch: true` и `min_evaluations` не меньше 1.

Вариант каркаса один (`V3`), модель оценки одна, поэтому ключей `variants` и `eval_models` нет. Прогон либо
целиком открытый, либо целиком test: у test всё, кроме токенов и агрегатов, лежит в закрытой папке C.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from dtllm.tasks.gsm.runs.plan import PlanError, check_run_id
from dtllm.tasks.ihtc.search import METHOD_NAMES
from dtllm.tasks.ihtc.split.layout import WAVES

from .units import PARTS, RunContext

TEMPLATES = ("agent_shell_c1", "agent_shell_c2")
AUDIT_RULES = ("v2", "v3")
_ITEM_KEYS = {"name", "part", "units", "agent_models", "repeats", "budget_k", "baselines", "harness"}
_TOP_KEYS = {"version", "note", "items", "run_id", "template", "audit_rule", "wave"}

__all__ = ["PlanError", "check_run_id", "PlanItem", "Plan", "RunDirs", "parse_plan", "load_plan"]


@dataclass(frozen=True)
class PlanItem:
    name: str
    part: str
    units: str | tuple[str, ...]
    agent_models: tuple[str, ...]
    repeats: int
    budget_k: int
    baseline_methods: tuple[str, ...]
    baseline_seeds: tuple[int, ...]
    min_evaluations: int = 0
    batch: bool = False


@dataclass(frozen=True)
class Plan:
    version: int
    note: str
    items: tuple[PlanItem, ...]
    sha256: str
    text: str = field(repr=False, compare=False, default="")
    template: str = "agent_shell_c1"
    audit_rule: str = "v3"
    wave: str = "v1"                   # волна test: v1 | v2 (закрытая папка <closed C>/v2/)

    @property
    def is_test(self) -> bool:
        return any(i.part == "test" for i in self.items)


def _strings(value, what: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(x, str) for x in value):
        raise PlanError(f"{what}: непустой список строк.")
    return tuple(value)


def parse_plan(text: str) -> Plan:
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("items"), list) or not data["items"]:
        raise PlanError("план: version: 1 и непустой список items.")
    if set(data) - _TOP_KEYS:
        raise PlanError(f"план: неизвестные ключи {sorted(set(data) - _TOP_KEYS)}.")
    items = []
    for n, raw in enumerate(data["items"]):
        if not isinstance(raw, dict) or set(raw) - _ITEM_KEYS:
            raise PlanError(f"items[{n}]: неизвестные ключи "
                            f"{sorted(set(raw) - _ITEM_KEYS) if isinstance(raw, dict) else raw}.")
        part = raw.get("part")
        if part not in PARTS:
            raise PlanError(f"items[{n}].part: одна из {PARTS}.")
        units = raw.get("units", "all")
        if isinstance(units, list):
            units = _strings(units, f"items[{n}].units")
            if part == "test":
                raise PlanError(f"items[{n}]: для test явные id единиц недопустимы; используйте all.")
        elif units != "all":
            raise PlanError(f"items[{n}].units: all | список id.")
        models = _strings(raw["agent_models"], f"items[{n}].agent_models") if raw.get("agent_models") else ()
        repeats, k = raw.get("repeats", 1), raw.get("budget_k")
        if type(repeats) is not int or repeats < 1:
            raise PlanError(f"items[{n}].repeats: целое >= 1.")
        if type(k) is not int or k < 1:
            raise PlanError(f"items[{n}].budget_k: целое >= 1.")
        bl = raw.get("baselines") or {}
        methods = tuple(bl.get("methods", ()))
        if set(methods) - set(METHOD_NAMES):
            raise PlanError(f"items[{n}].baselines.methods: из {list(METHOD_NAMES)}.")
        seeds = bl.get("seeds", 3)
        seeds = tuple(range(seeds)) if type(seeds) is int else tuple(seeds)
        if not seeds or not all(type(s) is int for s in seeds):
            raise PlanError(f"items[{n}].baselines.seeds: целое число повторов или список seed-ов.")
        if not models and not methods:
            raise PlanError(f"items[{n}]: нужен хотя бы один из ключей agent_models, baselines.")
        harness = raw.get("harness") or {}
        if not isinstance(harness, dict) or set(harness) - {"min_evaluations", "batch"}:
            raise PlanError(f"items[{n}].harness: только ключи min_evaluations и batch.")
        min_evaluations, batch = harness.get("min_evaluations", 0), harness.get("batch", False)
        if type(min_evaluations) is not int or not 0 <= min_evaluations <= k:
            raise PlanError(f"items[{n}].harness.min_evaluations: целое от 0 до budget_k.")
        if type(batch) is not bool:
            raise PlanError(f"items[{n}].harness.batch: true или false.")
        items.append(PlanItem(raw.get("name") or f"item{n}", part, units, models, repeats, k, methods, seeds,
                              min_evaluations, batch))
    if len({i.part == "test" for i in items}) > 1:
        raise PlanError("план смешивает test с открытыми частями: разделите на два прогона.")
    template, audit_rule = data.get("template", "agent_shell_c1"), data.get("audit_rule", "v3")
    if template not in TEMPLATES:
        raise PlanError(f"план: template из {TEMPLATES}.")
    if template == "agent_shell_c2" and any(i.agent_models and not (i.batch and i.min_evaluations) for i in items):
        raise PlanError("план: agent_shell_c2 требует harness с batch: true и min_evaluations не меньше 1.")
    if audit_rule not in AUDIT_RULES:
        raise PlanError("план: audit_rule — v2 или v3.")
    wave = data.get("wave", "v1")
    if wave not in WAVES:
        raise PlanError("план: wave — v1 или v2.")
    if wave != "v1" and any(i.part != "test" for i in items):
        raise PlanError("план: wave v2 только для part: test.")
    return Plan(1, str(data.get("note", "")), tuple(items), hashlib.sha256(text.encode("utf-8")).hexdigest(), text,
                template, audit_rule, wave)


def load_plan(path: Path) -> Plan:
    return parse_plan(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class RunDirs:
    """Открытая часть всегда в derived; у test данные (журналы, записи, отображения) только в закрытой папке C."""
    public: Path
    private: Path | None

    @classmethod
    def of(cls, ctx: RunContext, run_id: str, is_test: bool) -> "RunDirs":
        check_run_id(run_id)
        return cls(ctx.run_dir(run_id), ctx.layout.closed / "runs" / run_id if is_test else None)

    @property
    def data(self) -> Path:
        return self.private if self.private is not None else self.public

    def create(self) -> None:
        self.public.mkdir(parents=True, exist_ok=False)
        if self.private is not None:
            self.private.mkdir(parents=True, exist_ok=False)
            self.private.chmod(0o700)
