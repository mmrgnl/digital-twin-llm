"""derived: сверка с независимой реализацией main.py (pandas + networkx, чтение .xls напрямую)."""
import math

import networkx as nx
import pandas as pd
import pytest
from scipy.stats import norm

from dtllm.tasks.gsm.canon.load import load_all
from dtllm.tasks.gsm.model.derived import compute_derived
from dtllm.tasks.gsm.paths import WILLEMS_XLS

IDS = [f"{i:02d}" for i in range(1, 39)]
ARTIFACT = {"19": 12, "23": 1, "24": 6}


@pytest.fixture(scope="module")
def chains():
    return load_all()


@pytest.fixture(scope="module")
def xls():
    return pd.ExcelFile(WILLEMS_XLS)


def main_py_reference(xls, ins):
    """Построчное воспроизведение main.py, строки 51-131."""
    nodes_data = pd.read_excel(xls, sheet_name=ins + "_SD", dtype=object).fillna(0)
    nodes_dic = nodes_data.to_dict()
    edges_data = pd.read_excel(xls, sheet_name=ins + "_LL")
    edges_data.rename(columns={"sourceStage": "source", "destinationStage": "target"}, inplace=True)
    G = nx.from_pandas_edgelist(edges_data, create_using=nx.DiGraph())
    for i in range(G.number_of_nodes()):
        v = nodes_dic["Stage Name"][i]
        G.nodes[v]["time"] = nodes_dic["stageTime"][i]
        G.nodes[v]["ser_level"] = nodes_dic["serviceLevel"][i]
        G.nodes[v]["cum_cost"] = nodes_dic["stageCost"][i]
        G.nodes[v]["cum_std_dev"] = nodes_dic["stdDevDemand"][i]
        G.nodes[v]["max_time"] = -1
    no_pred, no_succ, mid = [], [], []
    for j in list(G.nodes):
        if not list(G.predecessors(j)):
            no_pred.append(j)
        elif not list(G.successors(j)):
            no_succ.append(j)
        else:
            mid.append(j)
    for i in sorted(nodes_dic["relDepth"].items(), key=lambda x: x[1]):
        a = nodes_dic["Stage Name"][i[0]]
        for v in G.predecessors(a):
            G.nodes[v]["cum_std_dev"] = math.sqrt(G.nodes[v]["cum_std_dev"] ** 2 + G.nodes[a]["cum_std_dev"] ** 2)
    for i in sorted(nodes_dic["relDepth"].items(), key=lambda x: x[1], reverse=True):
        a = nodes_dic["Stage Name"][i[0]]
        for s in G.successors(a):
            G.nodes[s]["cum_cost"] += G.nodes[a]["cum_cost"]
    for i in no_pred:
        G.nodes[i]["max_time"] = G.nodes[i]["time"]
    lst = mid + no_succ
    while lst:
        k = lst[0]
        mts = [G.nodes[p]["max_time"] for p in G.predecessors(k)]
        if min(mts) != -1:
            G.nodes[k]["max_time"] = G.nodes[k]["time"] + max(mts)
            lst.remove(k)
        else:
            lst.append(lst.pop(lst.index(k)))
    z = norm.ppf(max(G.nodes[j]["ser_level"] for j in no_succ))
    return G, z


@pytest.mark.parametrize("cid", IDS)
def test_moncayo_matches_main_py(cid, chains, xls):
    G, z = main_py_reference(xls, cid)
    d = compute_derived(chains[cid], "moncayo")
    assert d.z == pytest.approx(z, rel=1e-12)
    assert set(d.cum_cost) == set(G.nodes)
    for v in G.nodes:
        n = G.nodes[v]
        assert d.cum_cost[v] == pytest.approx(n["cum_cost"], rel=1e-9, abs=1e-9)
        assert d.cum_std[v] == pytest.approx(n["cum_std_dev"], rel=1e-9, abs=1e-9)
        assert d.max_time[v] == pytest.approx(n["max_time"], rel=1e-9, abs=1e-9)
        assert d.coef[v] == pytest.approx(0.2 * z * n["cum_cost"] * n["cum_std_dev"], rel=1e-9, abs=1e-9)


def test_stable_tie_order_matters():
    """Порядок при равных rel_depth влияет на результат: проверяем на цепи 19, что он не теряется."""
    from dtllm.tasks.gsm.canon.load import Chain
    c = load_all()["19"]
    reordered = Chain(c.chain_id, c.source, c.flags, tuple(reversed(c.stages)), c.arcs)
    a, b = compute_derived(c, "moncayo"), compute_derived(reordered, "moncayo")
    assert any(abs(a.cum_cost[k] - b.cum_cost[k]) > 1e-9 for k in a.cum_cost)


def test_modes_differ_only_on_artifact_chains(chains):
    for cid, c in chains.items():
        m, t = compute_derived(c, "moncayo"), compute_derived(c, "topological")
        diff = [k for k in m.cum_cost if abs(m.cum_cost[k] - t.cum_cost[k]) > 1e-9 * max(1.0, abs(t.cum_cost[k]))]
        if cid in ARTIFACT:
            assert c.flags["relDepth_order_artifact"]
            assert len(diff) == ARTIFACT[cid], cid
        else:
            assert not c.flags["relDepth_order_artifact"]
            assert diff == [], cid
        # остальные величины режимом не меняются
        for k in m.cum_std:
            assert m.cum_std[k] == pytest.approx(t.cum_std[k], rel=1e-9)
        assert m.max_time == t.max_time and m.z == t.z


def test_topological_matches_path_multiplicity(chains):
    """cum_cost (topological) = стоимость стадии + сумма cum_cost предшественников (с кратностью путей)."""
    for cid in ("01", "07", "19"):
        c = chains[cid]
        t = compute_derived(c, "topological")
        for s in c.stages:
            exp = s.stage_cost + sum(t.cum_cost[p] for p in c.predecessors(s.id))
            # сумма по дугам: каждая дуга (p, s) прибавляет cum_cost[p]
            assert t.cum_cost[s.id] == pytest.approx(exp, rel=1e-9)


def test_bad_aggregation(chains):
    with pytest.raises(ValueError):
        compute_derived(chains["01"], "x")
