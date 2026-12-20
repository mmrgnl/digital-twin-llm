"""Конвертер: .xls Willems -> canon/A/chain_NN.yaml.

Порядок стадий = порядок строк листа NN_SD, порядок дуг = порядок строк NN_LL.
Пропуски в числовых столбцах заменяются нулём (как fillna(0) в main.py);
исключение: stage_time_std (столбец «stdDev stageTime»), пропуск = null.
Запись детерминирована: повторный запуск даёт побайтно те же файлы.

Запуск: .venv/bin/python -m dtllm.tasks.gsm.canon.convert [--chains 01 19 38] [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import xlrd

from dtllm.tasks.gsm.paths import CANON_A_DIR, WILLEMS_XLS

CHAIN_IDS = [f"{i:02d}" for i in range(1, 39)]

# столбец листа SD -> поле канона
_NUMERIC_COLUMNS = {
    "stageTime": "stage_time",
    "stageCost": "stage_cost",
    "avgDemand": "avg_demand",
    "stdDevDemand": "std_dev_demand",
    "serviceLevel": "service_level",
    "maxServiceTime": "max_service_time",
}
STD_COLUMN = "stdDev stageTime"
# столбцы листа, которых нет в каноне (по спецификации)
_UNUSED_COLUMNS_NOTE = "stageClassification, stageTime_k, stageTime_%_k (k=1..6), xPosition, yPosition"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _num(value) -> float:
    """Пропуск (пустая ячейка) -> 0.0."""
    if value == "" or value is None:
        return 0.0
    return float(value)


def read_chain(book: xlrd.book.Book, chain_id: str, source: dict) -> dict:
    sd = book.sheet_by_name(f"{chain_id}_SD")
    ll = book.sheet_by_name(f"{chain_id}_LL")
    header = [str(h) for h in sd.row_values(0)]
    col = {name: header.index(name) for name in header}
    stages = []
    for r in range(1, sd.nrows):
        row = sd.row_values(r)
        if row[col["Stage Name"]] == "":
            continue
        st = {"id": str(row[col["Stage Name"]])}
        for src_name, field in _NUMERIC_COLUMNS.items():
            st[field] = _num(row[col[src_name]])
        st["rel_depth"] = int(_num(row[col["relDepth"]]))
        raw_std = row[col[STD_COLUMN]]
        st["stage_time_std"] = None if raw_std == "" else float(raw_std)
        stages.append(st)

    lh = [str(h) for h in ll.row_values(0)]
    cs, cd = lh.index("sourceStage"), lh.index("destinationStage")
    arcs = []
    for r in range(1, ll.nrows):
        row = ll.row_values(r)
        if row[cs] == "":
            continue
        arcs.append({"source": str(row[cs]), "target": str(row[cd])})

    return {
        "chain_id": chain_id,
        "source": dict(source, sheets=[f"{chain_id}_SD", f"{chain_id}_LL"]),
        "flags": compute_flags(stages, arcs),
        "stages": stages,
        "arcs": arcs,
    }


def compute_flags(stages: list[dict], arcs: list[dict]) -> dict:
    depth = {s["id"]: s["rel_depth"] for s in stages}
    artifact = any(depth[a["source"]] <= depth[a["target"]] for a in arcs)
    has_succ = {a["source"] for a in arcs}
    levels = {s["service_level"] for s in stages if s["id"] not in has_succ}
    return {"relDepth_order_artifact": artifact, "mixed_service_levels": len(levels) > 1}


# ---------- детерминированная запись YAML ----------

def _scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError("нефинитное число в каноне")
        s = repr(v)
        if "e" in s and "." not in s.split("e")[0]:  # YAML 1.1: 1e-05 не число
            m, e = s.split("e")
            s = f"{m}.0e{e}"
        return s
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    raise TypeError(type(v))


def _flow(d: dict) -> str:
    return "{" + ", ".join(f"{k}: {_scalar(v)}" for k, v in d.items()) + "}"


def dump_chain(chain: dict) -> str:
    src = chain["source"]
    src_line = (f"source: {_flow(dict(file=src['file'], sha256=src['sha256']))[:-1]}, "
                f"sheets: [{', '.join(_scalar(s) for s in src['sheets'])}]")
    if "parent_chain" in src:  # копия этапа 4
        pert = _flow(dict(version=src["perturbation"]["version"], seed_id=src["perturbation"]["seed_id"]))
        src_line += f", parent_chain: {_scalar(src['parent_chain'])}, perturbation: {pert}"
    lines = [
        f"chain_id: {_scalar(chain['chain_id'])}",
        src_line + "}",
        f"flags: {_flow(chain['flags'])}",
        "stages:",
    ]
    lines += [f"  - {_flow(s)}" for s in chain["stages"]]
    lines.append("arcs:")
    lines += [f"  - {_flow(a)}" for a in chain["arcs"]]
    return "\n".join(lines) + "\n"


def convert(chain_ids: list[str] | None = None, out_dir: Path | None = None,
            xls_path: Path | None = None) -> list[Path]:
    xls_path = Path(xls_path or WILLEMS_XLS)
    out_dir = Path(out_dir or CANON_A_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    book = xlrd.open_workbook(str(xls_path))
    source = {"file": xls_path.name, "sha256": file_sha256(xls_path)}
    written = []
    for cid in chain_ids or CHAIN_IDS:
        text = dump_chain(read_chain(book, cid, source))
        path = out_dir / f"chain_{cid}.yaml"
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chains", nargs="*", help="номера цепей (01 19 38); по умолчанию все 38")
    ap.add_argument("--out", type=Path, default=None, help="каталог вывода (по умолчанию canon/A)")
    args = ap.parse_args(argv)
    ids = [f"{int(c):02d}" for c in args.chains] if args.chains else None
    paths = convert(ids, args.out)
    print(f"записано файлов: {len(paths)}")


if __name__ == "__main__":
    main()
