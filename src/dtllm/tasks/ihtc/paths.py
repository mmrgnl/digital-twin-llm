"""Пути данных семейства C. Исходные данные только читаются, производные пишутся в derived/."""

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
