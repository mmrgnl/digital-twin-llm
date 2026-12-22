"""Пути данных семейства C. Исходные данные только читаются, производные пишутся в derived/."""

import os
from pathlib import Path

from dtllm.core.paths import DERIVED_DIR, REPO_ROOT

DATA_C_DIR = REPO_ROOT / "data" / "C_ihtc2024"
TOY_JSON = DATA_C_DIR / "toy.json"
TOY_SOLUTION = DATA_C_DIR / "toy_solution.json"
SMALL_DIR = DATA_C_DIR / "ihtp_small"
GENERATOR_DIR = DATA_C_DIR / "ihtc2024_generator"
VALIDATOR_SOURCE = DATA_C_DIR / "IHTP_Validator.cc"
JSON_HPP_DIR = DATA_C_DIR / "third_party" / "nlohmann_json_3.11.3"
VALIDATOR_BINARY = DERIVED_DIR / "tools" / "ihtp_validator" / "IHTP_Validator"

SCHEMA_PATH = REPO_ROOT / "schemas" / "ihtc_canon.schema.json"
CANON_C_DIR = REPO_ROOT / "canon" / "C"
REFERENCE_C_DIR = DERIVED_DIR / "reference" / "C"

# разбиение C: открытые части (tune, validation) в derived/, test только в закрытой папке
PUBLIC_CANON_C_DIR = DERIVED_DIR / "canon" / "C_split"
PUBLIC_REF_C_DIR = REFERENCE_C_DIR / "split"
SPLIT_C_YAML = REPO_ROOT / "experiments" / "ihtc" / "split_C.yaml"
# волна v2: только свежая часть test в <closed C>/v2/; файлы и split_C.yaml волны v1 не меняются
SPLIT_C_V2_YAML = SPLIT_C_YAML.with_name("split_C_v2.yaml")
BASELINES_TUNE_DIR = DERIVED_DIR / "experiments" / "ihtc" / "baselines_tune"

CLOSED_C_ENV = "DTLLM_CLOSED_DIR_C"
DEFAULT_CLOSED_C_DIR = Path("~/digital_twin_closed/C")


def closed_dir_c() -> Path:
    """Закрытая папка семейства C (из DTLLM_CLOSED_DIR_C или по умолчанию). Не создаёт её."""
    value = os.environ.get(CLOSED_C_ENV)
    return Path(value).expanduser() if value else DEFAULT_CLOSED_C_DIR.expanduser()
