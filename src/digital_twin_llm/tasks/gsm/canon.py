"""YAML/JSON на входе, неизменяемые объекты оценщика на выходе."""

import json
from fractions import Fraction
from importlib.resources import files
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode
from yaml.resolver import BaseResolver

from .gsm import Candidate, Case, Duration, ServiceTimes, Stage, build_graph


class CanonLoader(yaml.SafeLoader):
    """Ключи YAML должны быть строками и не могут повторяться."""


def _read_mapping(loader: CanonLoader, node: MappingNode) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str) or key in mapping:
            raise ConstructorError(
                None, None, "Ожидается уникальный строковый ключ.", key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node)
    return mapping


CanonLoader.add_constructor(BaseResolver.DEFAULT_MAPPING_TAG, _read_mapping)


def _validator(name: str) -> Draft202012Validator:
    schema = files("digital_twin_llm.schemas").joinpath(name).read_text(encoding="utf-8")
    return Draft202012Validator(json.loads(schema))


_CASE_SCHEMA = _validator("gsm-case.schema.json")
_CANDIDATE_SCHEMA = _validator("gsm-candidate.schema.json")


def _validate(validator: Draft202012Validator, document: object) -> None:
    try:
        validator.validate(document)
    except ValidationError as error:
        raise ValueError(f"{error.json_path}: {error.message}") from error


def _json_mapping(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise ValueError("JSON содержит повторяющиеся ключи.")
    return mapping


def _read(path: Path) -> Any:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        try:
            return json.loads(text, object_pairs_hook=_json_mapping)
        except ValueError as error:
            raise ValueError(f"{path.name}: ошибка JSON: {error}") from error
    try:
        return yaml.load(text, Loader=CanonLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"{path.name}: ошибка YAML/JSON:\n{error}") from error


def _finite(value: int | float, field: str) -> float:
    try:
        if isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"{field}: ожидается конечное число в диапазоне float.")


def parse_duration(value: int | float, field: str) -> Duration:
    if isinstance(value, int):
        return value
    _finite(value, field)
    if value.is_integer():
        return int(value)
    # Десятичные значения сравниваются без накопления ошибок float на путях.
    return Fraction(str(value))


def case_from_document(document: dict[str, Any]) -> Case:
    _validate(_CASE_SCHEMA, document)
    durations: dict[str, Duration] = {}
    stages: list[Stage] = []
    for raw in document["stages"]:
        stage_id = raw["id"]
        if stage_id in durations:
            raise ValueError(f"Повтор ID стадии: {stage_id}.")
        for field, value in raw.get("source_parameters", {}).items():
            _finite(value, f"{stage_id}.{field}")
        durations[stage_id] = parse_duration(raw["processing_time"], f"{stage_id}.processing_time")
        limit = raw.get("max_outbound_service_time")
        net_limit = raw.get("max_net_lead_time")
        stages.append(Stage(
            stage_id,
            durations[stage_id],
            _finite(raw["inventory_cost_coefficient"], f"{stage_id}.inventory_cost_coefficient"),
            None if limit is None else parse_duration(limit, f"{stage_id}.max_outbound_service_time"),
            None if net_limit is None else parse_duration(net_limit, f"{stage_id}.max_net_lead_time"),
        ))
    edges = tuple((edge["source"], edge["target"]) for edge in document["edges"])
    return Case(document["case_id"], document["time_unit"], tuple(stages), edges, build_graph(durations, edges))


def candidate_from_document(document: dict[str, Any]) -> Candidate:
    _validate(_CANDIDATE_SCHEMA, document)
    stages = {
        stage: ServiceTimes(int(times["si"]), int(times["s"]))
        for stage, times in document["stages"].items()
    }
    return Candidate(document["case_id"], MappingProxyType(stages))


def load_case(path: Path) -> Case:
    return case_from_document(_read(path))


def load_candidate(path: Path) -> Candidate:
    return candidate_from_document(_read(path))
