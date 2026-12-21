"""Возмущённые копии B: детерминизм, нейтральные изменения не меняют задачу, фильтр."""

import copy

import yaml

from dtllm.tasks.salbp.canon.load import instance_from_dict, load_instance
from dtllm.tasks.salbp.exact.cpsat import solve
from dtllm.tasks.salbp.model.evaluate import evaluate
from dtllm.tasks.salbp.model.graph import ancestor_masks
from dtllm.tasks.salbp.perturb import (
    PerturbParams, check_copy, copy_id_from_seed, derive_seed, map_assignment, perturb_instance,
    perturb_instance_full, seed_id_from_seed,
)
from dtllm.tasks.salbp.perturb.core import transitive_reduction
from dtllm.tasks.salbp.split.pipeline import choose_attempt

from .conftest import MEDIUM


def medium_dict():
    return yaml.safe_load(MEDIUM.read_text(encoding="utf-8"))


NEUTRAL = PerturbParams(time_sigma=0.0, time_clip=(1.0, 1.0), edge_drop=0.0, edge_add=0.0, redundant_frac=0.5)


def closure_pairs(inst):
    anc = ancestor_masks(inst)
    return {(a + 1, v + 1) for v, m in enumerate(anc) for a in range(inst.n) if (m >> a) & 1}


def test_deterministic_and_schema_valid():
    d = medium_dict()
    a, ra = perturb_instance_full(d, 777)
    b, rb = perturb_instance_full(d, 777)
    assert a == b and ra == rb
    assert perturb_instance(d, 778) != a
    inst = instance_from_dict(a)  # схема и ацикличность
    assert inst.n == d["n_tasks"] and inst.cycle_time == d["cycle_time"]
    assert all(t <= inst.cycle_time for t in inst.times)
    assert sorted(ra.values()) == list(range(1, inst.n + 1))
    assert d["instance_id"] not in str(a["instance_id"]) and a["name"] == a["instance_id"]
    assert a["instance_id"] == copy_id_from_seed(777) and a["source"]["perturbation"]["seed_id"] == seed_id_from_seed(777)
    assert derive_seed(1, 0) != derive_seed(1, 1)


def test_input_not_mutated():
    d = medium_dict()
    before = copy.deepcopy(d)
    perturb_instance(d, 5)
    assert d == before


def test_neutral_perturbation_preserves_problem():
    """Без изменения времён и реальных рёбер замыкание графа и оптимум сохраняются (меняется вид графа)."""
    d = medium_dict()
    orig = instance_from_dict(d)
    out, rename = perturb_instance_full(d, 31337, NEUTRAL)
    cp = instance_from_dict(out)
    inv = {v: k for k, v in rename.items()}
    assert {(inv[i], inv[j]) for i, j in closure_pairs(cp)} == closure_pairs(orig)
    assert {cp.times[rename[v] - 1] for v in range(1, orig.n + 1)} <= set(orig.times)
    assert all(cp.times[rename[v] - 1] == orig.times[v - 1] for v in range(1, orig.n + 1))
    # граф изменился по виду, но не по замыканию
    assert {(rename[i], rename[j]) for i, j in orig.edges} != set(cp.edges)
    assert solve(orig, 20).n_stations == solve(cp, 20).n_stations


def test_real_edge_changes_happen():
    d = medium_dict()
    params = PerturbParams(edge_drop=0.2, edge_add=0.2)
    out, rename = perturb_instance_full(d, 9, params)
    orig, cp = instance_from_dict(d), instance_from_dict(out)
    inv = {v: k for k, v in rename.items()}
    assert {(inv[i], inv[j]) for i, j in closure_pairs(cp)} != closure_pairs(orig)


def test_transitive_reduction():
    edges = {(1, 2), (2, 3), (1, 3), (3, 4), (1, 4)}
    assert transitive_reduction(4, edges) == {(1, 2), (2, 3), (3, 4)}


def test_filter_levels():
    d = medium_dict()
    orig = instance_from_dict(d)
    ref = solve(orig, 20)
    out, rename = perturb_instance_full(d, 4242, NEUTRAL)
    cp = instance_from_dict(out)
    res = solve(cp, 20)
    fr = check_copy(cp, rename, ref.assignment, res)
    # нейтральная копия: решение оригинала остаётся допустимым и оптимальным -> защита от заучивания не выполнена
    mapped = evaluate(cp, map_assignment(ref.assignment, rename))
    assert mapped.feasible and mapped.n_stations == res.n_stations
    assert fr.proven and fr.memory_ok is False and fr.level_reached == "relaxed"
    assert fr.passes("relaxed") and not fr.passes("memory_only") and not fr.passes("full")
    # неоптимальный результат солвера: копия отброшена
    res_bad = solve(cp, 20)
    res_bad.status = "FEASIBLE"
    assert check_copy(cp, rename, ref.assignment, res_bad).level_reached is None


def test_choose_attempt_fallback():
    from dtllm.tasks.salbp.perturb.filter import FilterResult
    full = FilterResult(True, True, 1, "full")
    mem = FilterResult(True, True, 0, "memory_only")
    rel = FilterResult(True, False, 0, "relaxed")
    assert choose_attempt([None, mem, full], "full") == (2, "full")
    assert choose_attempt([rel, mem], "full") == (1, "memory_only")
    assert choose_attempt([rel, None], "full") == (0, "relaxed")
    assert choose_attempt([None, None], "memory_only") == (None, "")
    assert choose_attempt([full], "memory_only") == (0, "memory_only")


def test_loaded_copy_roundtrip(tmp_path):
    from dtllm.tasks.salbp.canon.convert import dump_yaml
    out = perturb_instance(medium_dict(), 3)
    p = tmp_path / "c.yaml"
    p.write_text(dump_yaml(out), encoding="utf-8")
    assert load_instance(p).times == instance_from_dict(out).times
