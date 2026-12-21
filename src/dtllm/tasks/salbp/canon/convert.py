"""Конвертер исходных наборов SALBP-1 в канон canon/B/<набор>/<экземпляр>.yaml.

Наборы: `scholl1993` (269 экземпляров: 25 графов .IN2 × такты из xlsx) и `otto2013_n20|n50|n50perm|n100|n1000`
(файлы .alb внутри zip, такт 1000). Детерминированно: порядок ключей, форматирование и состав файлов
зависят только от исходников. Эталон (оптимум) в канон не пишется.

    .venv/bin/python -m dtllm.tasks.salbp.canon.convert --set scholl1993
    .venv/bin/python -m dtllm.tasks.salbp.canon.convert --set otto2013_n20 [--limit 50] [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import yaml

from dtllm.tasks.salbp.canon.formats import parse_alb, parse_in2
from dtllm.tasks.salbp.canon.load import instance_from_dict
from dtllm.tasks.salbp.paths import CANON_B_DIR, DATA_B_DIR, OTTO_DIR, SCHOLL_GRAPHS_DIR, SCHOLL_XLSX
from dtllm.tasks.salbp.reference.tables import OTTO_SETS, otto_instance_id, scholl_instance_id, scholl_rows

SETS = ["scholl1993", *OTTO_SETS]


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def md5_file(p: Path) -> str:
    return md5_bytes(p.read_bytes())


class _Dumper(yaml.SafeDumper):
    pass


def _seq(dumper, data):
    flow = all(isinstance(x, int) for x in data)  # короткие списки чисел (рёбра) в одну строку
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


_Dumper.add_representer(list, _seq)


def dump_yaml(d: dict) -> str:
    return yaml.dump(d, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=120)


def build_dict(instance_id: str, set_name: str, name: str, cycle: int, times: list[int],
               edges: list[tuple[int, int]], source: dict) -> dict:
    d = {
        "instance_id": instance_id,
        "problem": "SALBP-1",
        "set": set_name,
        "name": name,
        "n_tasks": len(times),
        "cycle_time": cycle,
        "tasks": [{"id": i + 1, "time": t} for i, t in enumerate(times)],
        "precedences": [[i, j] for i, j in edges],
        "source": source,
    }
    instance_from_dict(d)  # проверка по схеме и структуре
    return d


def iter_scholl() -> list[dict]:
    xlsx_md5 = md5_file(SCHOLL_XLSX)
    cache: dict[str, tuple[list[int], list[tuple[int, int]], str]] = {}
    out = []
    for fname, cycle, row in scholl_rows():
        if fname not in cache:
            p = SCHOLL_GRAPHS_DIR / fname
            raw = p.read_bytes()
            times, edges = parse_in2(raw.decode("latin-1"), fname)
            cache[fname] = (times, edges, md5_bytes(raw))
        times, edges, md5 = cache[fname]
        source = {
            "file": str(Path("scholl_1993/SALBP-data-sets/precedence graphs") / fname),
            "md5": md5,
            "cycle_time_file": str(SCHOLL_XLSX.relative_to(DATA_B_DIR)),
            "cycle_time_md5": xlsx_md5,
        }
        iid = scholl_instance_id(fname, cycle)
        assert iid == row.instance_id
        name = fname.rsplit(".", 1)[0].lower()
        out.append(build_dict(iid, "scholl1993", name, cycle, times, edges, source))
    return out


def iter_otto(set_name: str, limit: int | None = None) -> list[dict]:
    zip_name, _, _ = OTTO_SETS[set_name]
    zpath = OTTO_DIR / zip_name
    zmd5 = md5_file(zpath)
    out = []
    with zipfile.ZipFile(zpath) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".alb"))
        if limit:
            names = sorted(names, key=lambda n: _natural(n))[:limit]
        for n in names:
            raw = z.read(n)
            times, edges, cycle = parse_alb(raw.decode("latin-1"), n)
            stem = Path(n).stem
            iid = otto_instance_id(stem)
            source = {"file": f"{n}", "md5": md5_bytes(raw),
                      "archive": str(zpath.relative_to(DATA_B_DIR)), "archive_md5": zmd5}
            out.append(build_dict(iid, set_name, stem, cycle, times, edges, source))
    return out


def _natural(name: str):
    import re
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def write_set(dicts: list[dict], out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    for d in dicts:
        (out_dir / f"{d['instance_id']}.yaml").write_text(dump_yaml(d), encoding="utf-8")
    return len(dicts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=SETS, default="scholl1993")
    ap.add_argument("--limit", type=int, default=None, help="только первые N экземпляров Otto (по номеру)")
    ap.add_argument("--out", type=Path, default=CANON_B_DIR, help="корневой каталог канона (по умолчанию canon/B)")
    a = ap.parse_args(argv)
    dicts = iter_scholl() if a.set == "scholl1993" else iter_otto(a.set, a.limit)
    n = write_set(dicts, a.out / a.set)
    print(f"{a.set}: записано {n} экземпляров в {a.out / a.set}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
