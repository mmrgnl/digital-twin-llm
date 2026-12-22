"""Обёртка официального генератора (data/C_ihtc2024/ihtc2024_generator, файлы не меняются).

Распределения (пациенты, хирурги, операционные, жильцы, медсёстры, веса) берутся из
официального кода как есть. Обёртка добавляет:
1. фиксированный seed (глобальный random на время генерации, затем состояние возвращается);
2. точное число пациентов и любой горизонт (официальный CLI допускает только недели);
3. усечение пребывания жильцов горизонтом (при days < 14 официальный код даёт экземпляр,
   на котором валидатор выходит за границу массива);
4. защиту от зацикливания подбора пациентов (на малых размерах мощности хирурга может не
   хватить на обязательных);
5. отбор по выполнимости: если жадная эвристика (с перезапусками) не находит допустимого
   решения, берётся следующая попытка. Отбор смещает выборку в сторону менее тесных задач.
Приватные seed-ы test в репозиторий не записываются (этап C2).

    python -m dtllm.tasks.ihtc.generate.generator --seed 1 --patients 10 --days 14 --rooms 3 --out FILE
"""

import argparse
import importlib
import json
import random
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from ..model import Instance, evaluate
from ..model.greedy import greedy
from ..paths import GENERATOR_DIR

GENERATOR_VERSION = 1
MAX_ATTEMPTS = 200
MAX_PATIENT_DRAWS = 20_000


@dataclass(frozen=True)
class GenParams:
    """None: значение выбирает официальный генератор по своим формулам."""

    patients: int
    days: int
    rooms: int
    theaters: int | None = None
    surgeons: int | None = None
    skills: int | None = 3
    age_groups: int | None = 3
    mandatory_ratio: float | None = None


@dataclass(frozen=True)
class Generated:
    data: dict
    params: GenParams
    seed: int
    attempt: int  # номер принятой попытки (сколько отклонено до неё)


class _Stuck(Exception):
    pass


@lru_cache(maxsize=1)
def _official():
    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # не писать __pycache__ в data/
    sys.path.insert(0, str(GENERATOR_DIR))
    try:
        return importlib.import_module("ihgenerator"), importlib.import_module("ihhospital")
    finally:
        sys.path.remove(str(GENERATOR_DIR))
        sys.dont_write_bytecode = saved


def _draw(params: GenParams) -> dict:
    """Один вызов официального генератора при уже заданном состоянии random."""
    generator_module, hospital = _official()
    generator = generator_module.IHGenerator()
    generator.days = params.days
    generator.patients_density = params.patients / params.days
    generator.get_num_patients = lambda: params.patients
    generator.num_rooms = params.rooms
    for name, value in (("num_operating_theaters", params.theaters), ("num_surgeons", params.surgeons),
                        ("skills", params.skills), ("age_groups", params.age_groups),
                        ("mandatory_ratio", params.mandatory_ratio)):
        if value is not None:
            setattr(generator, name, value)

    original = hospital.Patient.RandomPatient
    draws = 0

    def limited(self, *args):
        nonlocal draws
        draws += 1
        if draws > MAX_PATIENT_DRAWS:
            raise _Stuck
        return original(self, *args)

    hospital.Patient.RandomPatient = limited
    try:
        data = json.loads(json.dumps(generator.generate_random_data()))
    finally:
        hospital.Patient.RandomPatient = original
    per_day = len(data["shift_types"])
    for occupant in data["occupants"]:
        stay = min(occupant["length_of_stay"], params.days)
        occupant["length_of_stay"] = stay
        for key in ("workload_produced", "skill_level_required"):
            occupant[key] = occupant[key][:stay * per_day]
    return data


def generate(seed: int, params: GenParams) -> Generated:
    state = random.getstate()
    try:
        for attempt in range(MAX_ATTEMPTS):
            random.seed(f"ihtc-gen-{GENERATOR_VERSION}:{seed}:{attempt}:{sorted(asdict(params).items())}")
            try:
                data = _draw(params)
            except _Stuck:
                continue
            instance = Instance(data)
            if evaluate(instance, greedy(instance, restarts=50)).feasible:
                return Generated(data, params, seed, attempt)
    finally:
        random.setstate(state)
    raise ValueError(f"за {MAX_ATTEMPTS} попыток не получен выполнимый экземпляр: seed={seed}, {params}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    for name in ("patients", "days", "rooms"):
        parser.add_argument(f"--{name}", type=int, required=True)
    for name in ("theaters", "surgeons"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = generate(args.seed, GenParams(args.patients, args.days, args.rooms, args.theaters, args.surgeons))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result.data, indent=2), encoding="utf-8")
    print(f"попытка {result.attempt}: {args.out}")


if __name__ == "__main__":
    main()
