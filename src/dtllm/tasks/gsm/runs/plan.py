"""План прогона: YAML в experiments/gsm/, проверка и размещение каталогов прогона.

```yaml
version: 1
note: произвольная пометка
template: agent_shell_v2         # необязательно: agent_shell_v2 (по умолчанию, A-v1) | agent_shell_v3 (A-v2) | agent_shell_v4 (A-v2, скрытая стоимость)
audit_rule: v2                   # необязательно: v2 (по умолчанию) | v3 (аудит A-v2)
wave: v1                         # необязательно: v1 (по умолчанию, A-v1) | v2 (A-v2: свежие копии test, <closed>/v2/; только part: test)
items:
  - name: pilot_small            # метка (необязательно)
    part: tune                   # tune | validation | control | test
    units: all                   # all | originals | copies | список id единиц (оригиналы "01", копии "cp...")
    clusters: ["01", "02"]       # необязательно: ограничить исходными цепями
    variants: [V1, V2, V3, V4]   # варианты агента (runs/variants.py)
    agent_models: [haiku, sonnet]
    repeats: 2                   # повторы на единицу
    budget_k: 50                 # K вызовов evaluate (у V1 всегда 1)
    eval_models: auto            # auto: moncayo, и corrected у h2_selected | список моделей
    baselines: {methods: [random_search, ...], seeds: 3}   # для runs.baselines
    cost_info: full              # необязательно: full (по умолчанию, A-v1) | form | hidden (стоимость скрыта; только с
                                 # template agent_shell_v4 и вариантами с обратной связью; у пункта без variants не используется)
```

Один прогон либо целиком открытый (tune, validation, control), либо целиком test: у test каноны,
эталоны, журналы и отображение «токен → единица» лежат только в закрытой папке.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from dtllm.tasks.gsm.search import METHOD_NAMES
from dtllm.tasks.gsm.split.layout import Layout

from dtllm.tasks.gsm.mcp_server.tools import COST_INFO_MODES

from .units import PARTS
from .variants import VARIANTS

RUN_ID_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
_ITEM_KEYS = {"name", "part", "units", "clusters", "variants", "agent_models", "repeats", "budget_k",
              "eval_models", "baselines", "cost_info"}


class PlanError(ValueError):
    """План прогона не прошёл проверку."""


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
    eval_models: str | tuple[str, ...]
    baseline_methods: tuple[str, ...]
    baseline_seeds: tuple[int, ...]
    cost_info: str = "full"           # режим сводки MCP-сервера: full | form | hidden


@dataclass(frozen=True)
class Plan:
    version: int
    note: str
    items: tuple[PlanItem, ...]
    sha256: str
    text: str = field(repr=False, compare=False, default="")
    template: str = "agent_shell_v2"   # шаблон промпта (prompts/<имя>.txt); по умолчанию как в A-v1
    audit_rule: str = "v2"             # правило аудита (runs/audit.py --rule); по умолчанию как в A-v1
    wave: str = "v1"                   # волна копий test: v1 (A-v1) | v2 (A-v2, закрытая папка <closed>/v2/)

    @property
    def is_test(self) -> bool:
        return any(i.part == "test" for i in self.items)


def check_run_id(run_id: str) -> str:
    if not run_id or not set(run_id) <= RUN_ID_CHARS or run_id.startswith("."):
        raise PlanError("run-id: буквы, цифры, точка, подчёркивание, дефис.")
    return run_id


def _tuple_of_str(value, what: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(x, (str, int)) for x in value):
        raise PlanError(f"{what}: непустой список строк.")
    return tuple(f"{x:02d}" if isinstance(x, int) else x for x in value)


def parse_plan(text: str) -> Plan:
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("items"), list) or not data["items"]:
        raise PlanError("план: version: 1 и непустой список items.")
    unknown_top = set(data) - {"version", "note", "items", "run_id", "template", "audit_rule", "wave"}
    if unknown_top:
        raise PlanError(f"план: неизвестные ключи {sorted(unknown_top)}.")
    items = []
    for n, raw in enumerate(data["items"]):
        if not isinstance(raw, dict) or set(raw) - _ITEM_KEYS:
            raise PlanError(f"items[{n}]: неизвестные ключи {sorted(set(raw) - _ITEM_KEYS) if isinstance(raw, dict) else raw}.")
        part = raw.get("part")
        if part not in PARTS:
            raise PlanError(f"items[{n}].part: одна из {PARTS}.")
        units = raw.get("units", "all")
        if isinstance(units, list):
            units = _tuple_of_str(units, f"items[{n}].units")
        elif units not in ("all", "originals", "copies"):
            raise PlanError(f"items[{n}].units: all | originals | copies | список id.")
        clusters = raw.get("clusters")
        clusters = _tuple_of_str(clusters, f"items[{n}].clusters") if clusters else None
        variants = _tuple_of_str(raw.get("variants", []), f"items[{n}].variants") if raw.get("variants") else ()
        if set(variants) - set(VARIANTS):
            raise PlanError(f"items[{n}].variants: из {list(VARIANTS)}.")
        agent_models = _tuple_of_str(raw["agent_models"], f"items[{n}].agent_models") if raw.get("agent_models") else ()
        repeats, k = raw.get("repeats", 1), raw.get("budget_k")
        if type(repeats) is not int or repeats < 1:
            raise PlanError(f"items[{n}].repeats: целое >= 1.")
        if type(k) is not int or k < 1:
            raise PlanError(f"items[{n}].budget_k: целое >= 1.")
        if variants and not agent_models:
            raise PlanError(f"items[{n}]: для variants нужны agent_models.")
        eval_models = raw.get("eval_models", "auto")
        if isinstance(eval_models, list):
            eval_models = tuple(eval_models)
            if not eval_models or set(eval_models) - {"moncayo", "corrected"}:
                raise PlanError(f"items[{n}].eval_models: moncayo и/или corrected.")
        elif eval_models != "auto":
            raise PlanError(f"items[{n}].eval_models: auto или список.")
        bl = raw.get("baselines") or {}
        methods = tuple(bl.get("methods", ())) if bl else ()
        if set(methods) - set(METHOD_NAMES):
            raise PlanError(f"items[{n}].baselines.methods: из {list(METHOD_NAMES)}.")
        seeds = bl.get("seeds", 3) if bl else 3
        seeds = tuple(range(seeds)) if type(seeds) is int else tuple(seeds)
        if not seeds or not all(type(s) is int for s in seeds):
            raise PlanError(f"items[{n}].baselines.seeds: целое число повторов или список seed-ов.")
        cost_info = raw.get("cost_info", "full")
        if cost_info not in COST_INFO_MODES:
            raise PlanError(f"items[{n}].cost_info: full, form или hidden.")
        if cost_info != "full" and variants:
            bad = [v for v in variants if VARIANTS[v].feedback != "on" or VARIANTS[v].one_shot]
            if bad:
                raise PlanError(f"items[{n}]: cost_info {cost_info} требует вариантов с обратной связью и бюджетом K (не {bad}).")
        if not variants and not methods:
            raise PlanError(f"items[{n}]: нужен хотя бы один из разделов variants, baselines.")
        if part == "test" and isinstance(units, tuple) and any(not u.isdigit() for u in units):
            raise PlanError(f"items[{n}]: для test явные id копий недопустимы (они приватные); используйте all/originals/copies.")
        items.append(PlanItem(raw.get("name") or f"item{n}", part, units, clusters, variants, agent_models, repeats, k,
                              eval_models, methods, seeds, cost_info))
    kinds = {i.part == "test" for i in items}
    if len(kinds) > 1:
        raise PlanError("план смешивает test с открытыми частями: разделите на два прогона.")
    template, audit_rule = data.get("template", "agent_shell_v2"), data.get("audit_rule", "v2")
    if template not in ("agent_shell_v2", "agent_shell_v3", "agent_shell_v4"):
        raise PlanError("план: template — agent_shell_v2, agent_shell_v3 или agent_shell_v4.")
    for it in items:
        if not it.variants:
            continue
        if template == "agent_shell_v4" and it.cost_info == "full":
            raise PlanError(f"{it.name}: шаблон agent_shell_v4 (скрытая стоимость) требует cost_info form или hidden.")
        if template != "agent_shell_v4" and it.cost_info != "full":
            raise PlanError(f"{it.name}: cost_info {it.cost_info} требует шаблона agent_shell_v4.")
    if audit_rule not in ("v2", "v3"):
        raise PlanError("план: audit_rule — v2 или v3.")
    wave = data.get("wave", "v1")
    if wave not in ("v1", "v2"):
        raise PlanError("план: wave — v1 или v2.")
    if wave == "v2" and any(i.part != "test" for i in items):
        raise PlanError("план: волна v2 содержит только часть test.")
    return Plan(1, str(data.get("note", "")), tuple(items), hashlib.sha256(text.encode("utf-8")).hexdigest(), text,
                template, audit_rule, wave)


def load_plan(path: Path) -> Plan:
    return parse_plan(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class RunDirs:
    """Каталоги прогона. Открытая часть всегда в derived; для test данные (журналы, записи, отображения)
    только в закрытой папке."""
    public: Path
    private: Path | None

    @classmethod
    def of(cls, layout: Layout, run_id: str, is_test: bool) -> "RunDirs":
        check_run_id(run_id)
        return cls(layout.derived / "experiments" / "gsm" / run_id,
                   layout.closed / "runs" / run_id if is_test else None)

    @property
    def data(self) -> Path:
        """Где лежат журналы, записи и отображения: у test закрытая папка, иначе открытая."""
        return self.private if self.private is not None else self.public

    def create(self) -> None:
        self.public.mkdir(parents=True, exist_ok=False)
        if self.private is not None:
            self.private.mkdir(parents=True, exist_ok=False)
            self.private.chmod(0o700)
