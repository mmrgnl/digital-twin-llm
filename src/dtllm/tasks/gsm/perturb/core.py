"""Возмущения цепи в сырых параметрах канона.

`perturb_chain(chain_dict, seed, params)` возвращает новый канон-словарь той же схемы.
Детерминированно по seed (отдельный `random.Random(seed)`, глобальный генератор не трогается).

Что меняется (независимо по стадиям):
- `stage_cost` у всех стадий: логнормальный множитель с обрезкой;
- `std_dev_demand` только у стадий без преемников (у внутренних он нулевой, не трогаем);
- `max_service_time` у стадий без преемников: целый сдвиг, результат не меньше нуля;
- `stage_time`: множитель с округлением до исходной точности (целые остаются целыми, иначе 0,1),
  положительное время остаётся положительным; меняет `max_time`;
- идентификаторы стадий заменяются нейтральными (`st0001`...), строки стадий и дуг перемешиваются.

Общий множитель на все `stage_cost` или все `std_dev_demand` и замена `service_level` запрещены:
они масштабируют цель и не меняют оптимальные сроки. Тест проверяет, что множители различаются.
"""

from __future__ import annotations

import copy
import hashlib
import math
import random
from dataclasses import asdict, dataclass

from dtllm.tasks.gsm.canon.convert import compute_flags

PERTURB_VERSION = "1"


@dataclass(frozen=True)
class PerturbParams:
    """Параметры возмущения с версией (записываются в манифест)."""

    version: str = PERTURB_VERSION
    cost_sigma: float = 0.3
    cost_clip: tuple[float, float] = (0.5, 2.0)
    std_sigma: float = 0.3
    std_clip: tuple[float, float] = (0.5, 2.0)
    service_shift: int = 2  # сдвиг max_service_time: целое из [-service_shift, service_shift]
    time_sigma: float = 0.15
    time_clip: tuple[float, float] = (0.7, 1.4)
    id_prefix: str = "st"

    def to_dict(self) -> dict:
        return asdict(self)


def derive_seed(base: int, attempt: int) -> int:
    """Seed попытки `attempt` из базового seed (64 бита, детерминированно)."""
    return int(hashlib.sha256(f"attempt:{base}:{attempt}".encode()).hexdigest()[:16], 16)


def seed_id_from_seed(seed: int) -> str:
    """Идентификатор seed (12 hex); сам seed по нему не восстанавливается за разумное время."""
    return hashlib.sha256(f"seed-id:{seed}".encode()).hexdigest()[:12]


def copy_id_from_seed(seed: int) -> str:
    """Нейтральный идентификатор копии `cp` + 8 hex (не содержит номера исходной цепи)."""
    return "cp" + hashlib.sha256(f"copy-id:{seed}".encode()).hexdigest()[:8]


def _clip(x: float, bounds: tuple[float, float]) -> float:
    return min(max(x, bounds[0]), bounds[1])


def _is_int(x: float) -> bool:
    return float(x) == math.floor(x)


def perturb_chain_full(chain_dict: dict, seed: int, params: PerturbParams | None = None) -> tuple[dict, dict[str, str]]:
    """Возмущённая копия и отображение исходный id -> новый id."""
    params = params or PerturbParams()
    rng = random.Random(seed)
    src = chain_dict
    has_succ = {a["source"] for a in src["arcs"]}
    stages = []
    for st in src["stages"]:  # фиксированный порядок обхода: исходный порядок строк
        new = dict(st)
        sink = st["id"] not in has_succ
        mult_cost = _clip(rng.lognormvariate(0.0, params.cost_sigma), params.cost_clip)
        mult_std = _clip(rng.lognormvariate(0.0, params.std_sigma), params.std_clip)
        shift = rng.randint(-params.service_shift, params.service_shift)
        mult_time = _clip(rng.lognormvariate(0.0, params.time_sigma), params.time_clip)

        if st["stage_cost"] > 0:
            new["stage_cost"] = max(round(st["stage_cost"] * mult_cost, 4), 1e-4)
        if sink and st["std_dev_demand"] > 0:
            new["std_dev_demand"] = max(round(st["std_dev_demand"] * mult_std, 4), 1e-4)
        if sink:
            new["max_service_time"] = float(max(0, int(round(st["max_service_time"])) + shift))
        if st["stage_time"] > 0:
            step = 1.0 if _is_int(st["stage_time"]) else 0.1
            t = round(round(st["stage_time"] * mult_time / step) * step, 1)
            new["stage_time"] = max(t, step)
            if st["stage_time_std"] is not None:
                new["stage_time_std"] = round(st["stage_time_std"] * new["stage_time"] / st["stage_time"], 6)
        stages.append(new)

    n = len(stages)
    width = max(4, len(str(n)))
    names = list(range(1, n + 1))
    rng.shuffle(names)
    rename = {st["id"]: f"{params.id_prefix}{names[i]:0{width}d}" for i, st in enumerate(stages)}
    row_order = list(range(n))
    rng.shuffle(row_order)
    out_stages = [dict(stages[i], id=rename[stages[i]["id"]]) for i in row_order]
    arcs = [{"source": rename[a["source"]], "target": rename[a["target"]]} for a in src["arcs"]]
    rng.shuffle(arcs)

    source = {k: copy.deepcopy(src["source"][k]) for k in ("file", "sha256", "sheets")}
    source["parent_chain"] = src["chain_id"]
    source["perturbation"] = {"version": params.version, "seed_id": seed_id_from_seed(seed)}
    out = {
        "chain_id": copy_id_from_seed(seed),
        "source": source,
        "flags": compute_flags(out_stages, arcs),
        "stages": out_stages,
        "arcs": arcs,
    }
    return out, rename


def perturb_chain(chain_dict: dict, seed: int, params: PerturbParams | None = None) -> dict:
    """Возмущённая копия канон-словаря (исходный словарь не меняется)."""
    return perturb_chain_full(chain_dict, seed, params)[0]
