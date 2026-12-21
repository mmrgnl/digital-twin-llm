"""План прогона B: YAML в experiments/salbp/, проверка и каталоги прогона.

```yaml
version: 1
note: произвольная пометка
template: agent_shell_b1         # необязательно: agent_shell_b1 (по умолчанию)
audit_rule: v3                   # необязательно: v3 (по умолчанию) | v2
items:
  - name: pilot                  # метка (необязательно)
    part: tune                   # tune | validation | test
    units: all                   # all | originals | copies | список id единиц (оригиналы и копии открытых частей)
    clusters: [gunther, n20_392] # необязательно: ограничить исходными графами
    variants: [V3]               # варианты агента (как в A: gsm.runs.variants; V1 одна оценка, V3 основной)
    agent_models: [haiku, sonnet]
    repeats: 1                   # повторы на единицу
    budget_k: 30                 # K вызовов evaluate/evaluate_patch (у V1 всегда 1)
    baselines: {methods: [random_priority, local_search], seeds: 3}   # для runs.baselines
```

Модели оценки в B нет (одна постановка), поэтому нет ключа `eval_models`. Прогон либо целиком открытый (tune,
validation), либо целиком test: у test каноны, эталоны, журналы и отображение «токен -> единица» лежат только в
закрытой папке B, явные id единиц test в плане запрещены.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from dtllm.tasks.gsm.runs.plan import PlanError, check_run_id
from dtllm.tasks.gsm.runs.variants import VARIANTS
from dtllm.tasks.salbp.search import METHOD_NAMES

from .units import RunContext

PARTS = ("tune", "validation", "test")
TEMPLATES = ("agent_shell_b1",)
AUDIT_RULES = ("v2", "v3")
_ITEM_KEYS = {"name", "part", "units", "clusters", "variants", "agent_models", "repeats", "budget_k", "baselines"}
_TOP_KEYS = {"version", "note", "items", "run_id", "template", "audit_rule"}

__all__ = ["PlanError", "check_run_id", "PlanItem", "Plan", "RunDirs", "parse_plan", "load_plan", "PARTS"]


@dataclass(frozen=True)
class PlanItem:
    name: str
    part: str
    units: str | tuple[str, ...]
    clusters: tuple[str, ...] | None
    variants: tuple[str, ...]
    agent_models: tuple[str, ...]
    repeats: int
    budget_k: int
    baseline_methods: tuple[str, ...]
    baseline_seeds: tuple[int, ...]


@dataclass(frozen=True)
class Plan:
    version: int
    note: str
    items: tuple[PlanItem, ...]
    sha256: str
    text: str = field(repr=False, compare=False, default="")
    template: str = "agent_shell_b1"
    audit_rule: str = "v3"

    @property
    def is_test(self) -> bool:
        return any(i.part == "test" for i in self.items)


def _strings(value, what: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(x, (str, int)) for x in value):
        raise PlanError(f"{what}: непустой список строк.")
    return tuple(str(x) for x in value)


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
        elif units not in ("all", "originals", "copies"):
            raise PlanError(f"items[{n}].units: all | originals | copies | список id.")
        clusters = raw.get("clusters")
        clusters = _strings(clusters, f"items[{n}].clusters") if clusters else None
        variants = _strings(raw["variants"], f"items[{n}].variants") if raw.get("variants") else ()
        if set(variants) - set(VARIANTS):
            raise PlanError(f"items[{n}].variants: из {list(VARIANTS)}.")
        agent_models = _strings(raw["agent_models"], f"items[{n}].agent_models") if raw.get("agent_models") else ()
        repeats, k = raw.get("repeats", 1), raw.get("budget_k")
        if type(repeats) is not int or repeats < 1:
            raise PlanError(f"items[{n}].repeats: целое >= 1.")
        if type(k) is not int or k < 1:
            raise PlanError(f"items[{n}].budget_k: целое >= 1.")
        if variants and not agent_models:
            raise PlanError(f"items[{n}]: для variants нужны agent_models.")
        bl = raw.get("baselines") or {}
        methods = tuple(bl.get("methods", ())) if bl else ()
        if set(methods) - set(METHOD_NAMES):
            raise PlanError(f"items[{n}].baselines.methods: из {list(METHOD_NAMES)}.")
        seeds = bl.get("seeds", 3) if bl else 3
        seeds = tuple(range(seeds)) if type(seeds) is int else tuple(seeds)
        if not seeds or not all(type(s) is int for s in seeds):
            raise PlanError(f"items[{n}].baselines.seeds: целое число повторов или список seed-ов.")
        if not variants and not methods:
            raise PlanError(f"items[{n}]: нужен хотя бы один из разделов variants, baselines.")
        if part == "test" and isinstance(units, tuple):
            raise PlanError(f"items[{n}]: для test явные id единиц недопустимы (копии приватные); "
                            "используйте all/originals/copies.")
        items.append(PlanItem(raw.get("name") or f"item{n}", part, units, clusters, variants, agent_models, repeats, k,
                              methods, seeds))
    if len({i.part == "test" for i in items}) > 1:
        raise PlanError("план смешивает test с открытыми частями: разделите на два прогона.")
    template, audit_rule = data.get("template", "agent_shell_b1"), data.get("audit_rule", "v3")
    if template not in TEMPLATES:
        raise PlanError(f"план: template из {TEMPLATES}.")
    if audit_rule not in AUDIT_RULES:
        raise PlanError("план: audit_rule — v2 или v3.")
    return Plan(1, str(data.get("note", "")), tuple(items), hashlib.sha256(text.encode("utf-8")).hexdigest(), text,
                template, audit_rule)


def load_plan(path: Path) -> Plan:
    return parse_plan(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class RunDirs:
    """Каталоги прогона. Открытая часть всегда в derived; у test данные (журналы, записи, отображения) только в
    закрытой папке B."""
    public: Path
    private: Path | None

    @classmethod
    def of(cls, ctx: RunContext, run_id: str, is_test: bool) -> "RunDirs":
        check_run_id(run_id)
        return cls(ctx.derived / "experiments" / "salbp" / run_id,
                   ctx.layout.closed / "runs" / run_id if is_test else None)

    @property
    def data(self) -> Path:
        return self.private if self.private is not None else self.public

    def create(self) -> None:
        self.public.mkdir(parents=True, exist_ok=False)
        if self.private is not None:
            self.private.mkdir(parents=True, exist_ok=False)
            self.private.chmod(0o700)
