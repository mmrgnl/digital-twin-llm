"""Канон (без потерь, детерминирован, схема), формат решений и сверка с валидатором."""

import json

import pytest

from dtllm.tasks.ihtc.canon.convert import dump_canon, from_canon, load_canon, to_canon
from dtllm.tasks.ihtc.model import Instance, Solution, evaluate
from dtllm.tasks.ihtc.paths import CANON_C_DIR, SMALL_DIR, TOY_JSON, TOY_SOLUTION
from dtllm.tasks.ihtc.validator import ValidatorUnavailable, run_validator
from dtllm.tasks.ihtc.validator.crosscheck import check_pair, check_random, existing_pairs

from .conftest import needs_validator

FILES = [TOY_JSON, *sorted(SMALL_DIR.glob("small*.json"))]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_canon_roundtrip_and_committed_file(path):
    data = json.loads(path.read_text())
    canon = to_canon(data, path.stem)
    assert from_canon(canon) == data
    stored = CANON_C_DIR / f"{path.stem}.yaml"
    assert stored.read_text() == dump_canon(canon)
    assert from_canon(load_canon(stored)) == data


def test_schema_rejects_bad_canon():
    data = json.loads(TOY_JSON.read_text())
    del data["patients"][5]["surgery_due_day"]  # обязательный пациент без срока
    with pytest.raises(ValueError):
        to_canon(data, "toy")
    with pytest.raises(ValueError):
        to_canon(json.loads(TOY_JSON.read_text()) | {"extra": 1}, "toy")


def test_toy_solution_and_roundtrip():
    instance = Instance(json.loads(TOY_JSON.read_text()))
    solution = Solution.from_json(instance, json.loads(TOY_SOLUTION.read_text()))
    result = evaluate(instance, solution)
    assert result.violations["RoomGenderMix"] == 3 and result.total_violations == 3
    assert result.total_cost == 292
    assert evaluate(instance, Solution.from_json(instance, solution.to_json(instance))) == result


def test_missing_binary_is_clear_error(tmp_path):
    with pytest.raises(ValidatorUnavailable, match="validator.build"):
        run_validator(TOY_JSON, TOY_SOLUTION, tmp_path / "none")


@needs_validator
def test_existing_solutions_match():
    pairs = existing_pairs()
    assert len(pairs) == 71
    for pair in pairs[:4] + pairs[31:33] + pairs[-2:]:
        assert check_pair(pair) == [], pair[1].name


@needs_validator
def test_random_solutions_match():
    from dtllm.tasks.ihtc.validator.build import GUARDED_BINARY, build_guarded

    if not GUARDED_BINARY.exists():
        build_guarded()
    report = check_random(80, seed=7)
    assert report["mismatched"] == []
    assert report["with_uncovered"] and report["all17_with_official"]
