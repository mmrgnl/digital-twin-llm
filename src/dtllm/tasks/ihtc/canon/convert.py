"""Конвертер JSON IHTP <-> YAML-канон. Детерминированный и без потерь.

Канон сохраняет все поля экземпляра под теми же именами (они уже английские) и в том же
порядке списков (порядок задаёт индексы валидатора). Добавляются только schema_version,
family и instance_id. Отсутствующие необязательные поля (surgery_due_day у необязательных
пациентов) остаются отсутствующими.

    python -m dtllm.tasks.ihtc.canon.convert                 # toy и small01-09 -> canon/C
    python -m dtllm.tasks.ihtc.canon.convert FILE.json --out DIR
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import jsonschema
import yaml

from ..paths import CANON_C_DIR, SCHEMA_PATH, SMALL_DIR, TOY_JSON

SCHEMA_VERSION = 1
HEADER = ("schema_version", "family", "instance_id")
ORDER = ("days", "shift_types", "skill_levels", "age_groups", "weights", "rooms",
         "operating_theaters", "surgeons", "occupants", "patients", "nurses")


@lru_cache(maxsize=1)
def _validator() -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))


def validate_canon(canon: dict) -> None:
    """Проверка по JSON Schema; первая ошибка поднимается как ValueError."""
    error = next(iter(_validator().iter_errors(canon)), None)
    if error is not None:
        raise ValueError(f"канон не проходит схему: {list(error.absolute_path)}: {error.message}")


def to_canon(instance: dict, instance_id: str) -> dict:
    unknown = set(instance) - set(ORDER)
    if unknown:
        raise ValueError(f"неизвестные поля экземпляра: {sorted(unknown)}")
    canon = {"schema_version": SCHEMA_VERSION, "family": "C", "instance_id": instance_id}
    canon.update({key: instance[key] for key in ORDER if key in instance})
    validate_canon(canon)
    return canon


def from_canon(canon: dict) -> dict:
    """Обратная проекция: исходный JSON IHTP."""
    return {key: value for key, value in canon.items() if key not in HEADER}


def dump_canon(canon: dict) -> str:
    return yaml.safe_dump(canon, sort_keys=False, allow_unicode=True, default_flow_style=None, width=120)


def load_canon(path: Path) -> dict:
    canon = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=yaml.CSafeLoader)
    validate_canon(canon)
    return canon


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="*", type=Path, help="JSON IHTP (по умолчанию toy и small01-09)")
    parser.add_argument("--out", type=Path, default=CANON_C_DIR)
    args = parser.parse_args(argv)
    files = args.files or [TOY_JSON, *sorted(SMALL_DIR.glob("small*.json"))]
    args.out.mkdir(parents=True, exist_ok=True)
    for path in files:
        canon = to_canon(json.loads(path.read_text(encoding="utf-8")), path.stem)
        (args.out / f"{path.stem}.yaml").write_text(dump_canon(canon), encoding="utf-8")
    print(f"записано канонов: {len(files)} -> {args.out}")


if __name__ == "__main__":
    main()
