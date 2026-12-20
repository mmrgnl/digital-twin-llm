import copy
import hashlib
from pathlib import Path

import pytest
import yaml

from dtllm.tasks.gsm.canon import convert as cv
from dtllm.tasks.gsm.canon.load import (CanonError, expected_counts_instance_description,
                              expected_counts_summary_tables, load_all, load_chain,
                              validate_data)
from dtllm.tasks.gsm.paths import CANON_A_DIR, WILLEMS_XLS

IDS = [f"{i:02d}" for i in range(1, 39)]
ARTIFACT = {"19", "23", "24"}
MIXED = {"10", "17", "28", "29", "31", "37", "38"}
INDEPENDENT_XLSX = Path("/private/tmp/claude-501/s/992331358345/scratchpad/wf/xls/MSOM-06-038-R2 Data Set in Excel.xlsx")


@pytest.fixture(scope="module")
def chains():
    return load_all()


def test_38_files_exist():
    assert sorted(p.name for p in CANON_A_DIR.glob("chain_*.yaml")) == [f"chain_{i}.yaml" for i in IDS]


def test_all_load_and_counts(chains):
    d, s = expected_counts_instance_description(), expected_counts_summary_tables()
    assert len(d) == len(s) == 38
    for cid, c in chains.items():
        assert (len(c.stages), len(c.arcs)) == d[cid] == s[cid]


def test_flags(chains):
    assert {c for c, ch in chains.items() if ch.flags["relDepth_order_artifact"]} == ARTIFACT
    assert {c for c, ch in chains.items() if ch.flags["mixed_service_levels"]} == MIXED


def test_source_hash(chains):
    sha = hashlib.sha256(WILLEMS_XLS.read_bytes()).hexdigest()
    for cid, c in chains.items():
        assert c.source["sha256"] == sha
        assert c.source["sheets"] == [f"{cid}_SD", f"{cid}_LL"]


def test_converter_deterministic(tmp_path):
    ids = ["01", "19", "38"]
    cv.convert(ids, tmp_path)
    first = {p.name: p.read_bytes() for p in tmp_path.glob("*.yaml")}
    cv.convert(ids, tmp_path)
    assert first == {p.name: p.read_bytes() for p in tmp_path.glob("*.yaml")}
    # и совпадает с закоммиченным каноном
    for name, data in first.items():
        assert data == (CANON_A_DIR / name).read_bytes()


def test_canon_up_to_date_with_converter(tmp_path):
    cv.convert(None, tmp_path)
    for i in IDS:
        n = f"chain_{i}.yaml"
        assert (tmp_path / n).read_bytes() == (CANON_A_DIR / n).read_bytes(), n


def _rows(ws):
    rows = list(ws.iter_rows(values_only=True))
    return rows[0], rows[1:]


@pytest.mark.skipif(not INDEPENDENT_XLSX.exists(), reason="нет xlsx-конвертации прототипа")
@pytest.mark.parametrize("cid", ["01", "02", "19", "23", "38"])
def test_values_match_independent_xlsx_reading(cid, chains):
    import openpyxl

    wb = openpyxl.load_workbook(INDEPENDENT_XLSX, read_only=True, data_only=True)
    h, rows = _rows(wb[f"{cid}_SD"])
    rows = [r for r in rows if r[0] is not None]
    ch = chains[cid]
    assert [r[0] for r in rows] == [s.id for s in ch.stages]  # порядок строк
    col = {n: i for i, n in enumerate(h)}
    z = lambda v: 0.0 if v in (None, "") else float(v)
    for r, s in zip(rows, ch.stages):
        assert s.stage_time == z(r[col["stageTime"]])
        assert s.stage_cost == z(r[col["stageCost"]])
        assert s.avg_demand == z(r[col["avgDemand"]])
        assert s.std_dev_demand == z(r[col["stdDevDemand"]])
        assert s.service_level == z(r[col["serviceLevel"]])
        assert s.max_service_time == z(r[col["maxServiceTime"]])
        assert s.rel_depth == int(z(r[col["relDepth"]]))
        sd = r[col["stdDev stageTime"]]
        if sd in (None, ""):
            assert s.stage_time_std is None
        else:  # xlsx-конвертация округляет до 15 значащих цифр
            assert s.stage_time_std == pytest.approx(float(sd), rel=1e-12)
    _, arcs = _rows(wb[f"{cid}_LL"])
    assert list(ch.arcs) == [(a, b) for a, b, *_ in arcs if a is not None]
    wb.close()


def test_known_values_chain01(chains):
    c = chains["01"]
    s = c.stage("Part_0001")
    assert (s.stage_time, s.stage_cost, s.rel_depth) == (28.0, 12.0, 2)
    assert s.stage_time_std == pytest.approx(11.224972160321824)
    assert c.stage("Retail_0001").std_dev_demand == 36.62
    assert c.arcs[0] == ("Manuf_0001", "Retail_0001")


# ---------- негативные проверки загрузчика ----------

def _data(cid="01"):
    return yaml.safe_load((CANON_A_DIR / f"chain_{cid}.yaml").read_text(encoding="utf-8"))


def _fails(d, match):
    with pytest.raises(CanonError, match=match):
        validate_data(d)


def test_negative_checks():
    d = _data(); d["stages"].append(copy.deepcopy(d["stages"][0])); _fails(d, "повторяются")
    d = _data(); d["arcs"].append({"source": "Nope", "target": "Part_0001"}); _fails(d, "несуществующую")
    d = _data(); d["arcs"].append(copy.deepcopy(d["arcs"][0])); _fails(d, "дубликаты")
    d = _data(); d["arcs"].append({"source": "Retail_0001", "target": "Manuf_0001"}); _fails(d, "цикл")
    d = _data(); d["arcs"].pop(); _fails(d, "Summary|instance_description")
    d = _data(); d["stages"][0]["rel_depth"] = -1; _fails(d, "схема")
    d = _data(); d["flags"]["relDepth_order_artifact"] = True; _fails(d, "флаги")
    d = _data(); del d["source"]; _fails(d, "схема")
