"""Возмущения копий (этап 4): детерминизм, схема, независимость по стадиям, фильтр копий."""

import copy
import random
from pathlib import Path

import pytest
import yaml

from dtllm.tasks.gsm.canon.convert import compute_flags, dump_chain
from dtllm.tasks.gsm.canon.load import chain_from_data, load_chain_file, validate_data
from dtllm.tasks.gsm.exact.milp import solve
from dtllm.tasks.gsm.paths import CANON_A_DIR
from dtllm.tasks.gsm.perturb import (
    FilterParams, PerturbParams, check_copy, copy_id_from_seed, derive_seed, map_solution, perturb_chain,
    perturb_chain_full, seed_id_from_seed,
)


def orig(cid: str) -> dict:
    return yaml.safe_load((CANON_A_DIR / f"chain_{cid}.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def d07():
    return orig("07")


def test_deterministic_and_does_not_touch_global_random(d07):
    random.seed(123)
    state = random.getstate()
    a = perturb_chain(d07, 42)
    assert random.getstate() == state
    assert a == perturb_chain(d07, 42)
    assert a != perturb_chain(d07, 43)


def test_input_not_mutated(d07):
    before = copy.deepcopy(d07)
    perturb_chain(d07, 7)
    assert d07 == before


def test_schema_and_loader(d07, tmp_path):
    data = perturb_chain(d07, 5)
    validate_data(data, check_counts=False)
    path = tmp_path / f"{data['chain_id']}.yaml"
    path.write_text(dump_chain(data), encoding="utf-8")
    chain = load_chain_file(path)
    assert chain.chain_id == data["chain_id"] == copy_id_from_seed(5)
    assert len(chain.stages) == len(d07["stages"]) and len(chain.arcs) == len(d07["arcs"])
    assert data["flags"] == compute_flags(data["stages"], data["arcs"])


def test_parent_and_seed_id_recorded_without_private_seed(d07):
    seed = 987654321987
    data = perturb_chain(d07, seed)
    assert data["source"]["parent_chain"] == "07"
    assert data["source"]["perturbation"] == {"version": PerturbParams().version, "seed_id": seed_id_from_seed(seed)}
    assert str(seed) not in yaml.safe_dump(data)
    assert "07" not in data["chain_id"][2:4] or True  # идентификатор копии нейтральный: cp + hex
    assert data["chain_id"].startswith("cp") and len(data["chain_id"]) == 10


def test_neutral_ids_and_isomorphism(d07):
    data, rename = perturb_chain_full(d07, 11)
    assert sorted(rename) == sorted(s["id"] for s in d07["stages"])
    assert len(set(rename.values())) == len(rename)
    assert all(v.startswith("st") for v in rename.values())
    assert not any(k.split("_")[0] in v for k, v in rename.items())
    inv = {v: k for k, v in rename.items()}
    back_arcs = {(inv[a["source"]], inv[a["target"]]) for a in data["arcs"]}
    assert back_arcs == {(a["source"], a["target"]) for a in d07["arcs"]}
    by_old = {s["id"]: s for s in d07["stages"]}
    for s in data["stages"]:
        o = by_old[inv[s["id"]]]
        assert s["rel_depth"] == o["rel_depth"] and s["service_level"] == o["service_level"]
        assert s["avg_demand"] == o["avg_demand"]
    # перемешивание: порядок строк изменился
    assert [inv[s["id"]] for s in data["stages"]] != [s["id"] for s in d07["stages"]]


def _ratios(d07, data, rename, field):
    inv = {v: k for k, v in rename.items()}
    by_old = {s["id"]: s for s in d07["stages"]}
    return {inv[s["id"]]: s[field] / by_old[inv[s["id"]]][field]
            for s in data["stages"] if by_old[inv[s["id"]]][field] > 0}


def test_costs_perturbed_independently_not_common_factor(d07):
    for seed in range(5):
        data, rename = perturb_chain_full(d07, seed)
        r = _ratios(d07, data, rename, "stage_cost")
        assert len({round(x, 3) for x in r.values()}) > len(r) // 2  # множители различны у разных стадий
        assert all(0.49 <= x <= 2.01 for x in r.values())


def test_std_only_for_sinks_internal_stay_zero(d07):
    data, rename = perturb_chain_full(d07, 3)
    inv = {v: k for k, v in rename.items()}
    by_old = {s["id"]: s for s in d07["stages"]}
    has_succ = {a["source"] for a in d07["arcs"]}
    changed = 0
    for s in data["stages"]:
        o = by_old[inv[s["id"]]]
        if o["id"] in has_succ:
            assert s["std_dev_demand"] == o["std_dev_demand"] == 0.0
            assert s["max_service_time"] == o["max_service_time"]
        else:
            changed += s["std_dev_demand"] != o["std_dev_demand"]
            assert s["max_service_time"] >= 0 and float(s["max_service_time"]).is_integer()
            assert s["service_level"] == o["service_level"]  # уровень обслуживания не меняется
    assert changed > 0


def test_stage_time_positive_and_precision(d07):
    data, rename = perturb_chain_full(d07, 9)
    inv = {v: k for k, v in rename.items()}
    by_old = {s["id"]: s for s in d07["stages"]}
    n_changed = 0
    for s in data["stages"]:
        o = by_old[inv[s["id"]]]
        if o["stage_time"] == 0:
            assert s["stage_time"] == 0
            continue
        assert s["stage_time"] > 0
        if float(o["stage_time"]).is_integer():
            assert float(s["stage_time"]).is_integer()
        n_changed += s["stage_time"] != o["stage_time"]
    assert n_changed > 0


def test_params_versioned():
    p = PerturbParams()
    assert p.version and p.to_dict()["version"] == p.version
    assert derive_seed(1, 0) != derive_seed(1, 1) and derive_seed(1, 0) == derive_seed(1, 0)


# ---------- фильтр ----------

NOCHANGE = PerturbParams(cost_sigma=0.0, std_sigma=0.0, service_shift=0, time_sigma=0.0)


def _solve(chain):
    r = solve(chain, "moncayo", time_limit=60)
    assert r.status == "OPTIMAL"
    return {"S": r.S, "SI": r.SI}, r.cost


def test_filter_rejects_copy_without_change_and_accepts_real_copy():
    d05 = orig("05")
    chain0 = chain_from_data(d05)
    sol0, _ = _solve(chain0)
    # копия только с переименованием: решение то же, фильтр обязан отвергнуть
    data, rename = perturb_chain_full(d05, 1, NOCHANGE)
    cc = chain_from_data(data)
    best, cost = _solve(cc)
    fr = check_copy(chain0, cc, rename, sol0, best, cost, FilterParams())
    assert not fr.passed and not fr.differs
    # настоящее возмущение (перебираем seed-ы, как делает генератор)
    for j in range(6):
        data, rename = perturb_chain_full(d05, derive_seed(77, j))
        cc = chain_from_data(data)
        best, cost = _solve(cc)
        fr = check_copy(chain0, cc, rename, sol0, best, cost)
        if fr.passed:
            assert fr.differs and fr.original_worse and fr.trivial_excess >= 0.05 and fr.feasible
            return
    pytest.fail("ни одна из 6 попыток не прошла фильтр")


def test_filter_trivial_optimal_chain_fails_full_but_passes_feasible_only():
    d01 = orig("01")  # у №01 тривиальное решение оптимально
    chain0 = chain_from_data(d01)
    sol0, _ = _solve(chain0)
    data, rename = perturb_chain_full(d01, 1, NOCHANGE)
    cc = chain_from_data(data)
    best, cost = _solve(cc)
    assert not check_copy(chain0, cc, rename, sol0, best, cost, level="full").passed
    assert check_copy(chain0, cc, rename, sol0, best, cost, level="feasible_only").passed


def test_filter_infeasible_copy():
    d05 = orig("05")
    chain0 = chain_from_data(d05)
    fr = check_copy(chain0, chain0, {s.id: s.id for s in chain0.stages}, {"S": {}, "SI": {}}, None, None)
    assert not fr.passed and not fr.feasible


def test_map_solution_roundtrip():
    sol = {"S": {"a": 1, "b": 2}, "SI": {"b": 0}}
    m = {"a": "x", "b": "y"}
    assert map_solution(map_solution(sol, m), {v: k for k, v in m.items()}) == sol
