"""CLI точного эталона B: derived/reference/B/exact/<набор>/<экземпляр>.json.

    .venv/bin/python -m dtllm.tasks.salbp.exact.run --set scholl1993 --max-n 75 --time-limit 90 --workers 4
    .venv/bin/python -m dtllm.tasks.salbp.exact.run --set scholl1993 --ids hahn_c2004 jackson_c10 --time-limit 30

Каждый экземпляр — отдельный файл с решением (назначение задач на станции), статусом (`OPTIMAL` | `FEASIBLE`
с границами), версией решателя и датой снимка. Возобновляемо (`--skip-existing`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from dtllm.tasks.salbp.canon.load import load_instance
from dtllm.tasks.salbp.exact.cpsat import solve
from dtllm.tasks.salbp.paths import CANON_B_DIR, REFERENCE_B_DIR

EXACT_DIR = REFERENCE_B_DIR / "exact"


def out_path(set_name: str, instance_id: str, root: Path = EXACT_DIR) -> Path:
    return root / set_name / f"{instance_id}.json"


def run_one(args) -> tuple[str, dict]:
    set_name, path, time_limit, threads, out_root = args
    inst = load_instance(path)
    res = solve(inst, time_limit=time_limit, num_workers=threads)
    d = res.to_dict()
    d.update({"instance_id": inst.instance_id, "set": set_name, "n_tasks": inst.n,
              "cycle_time": inst.cycle_time, "time_limit": time_limit, "threads": threads})
    p = out_path(set_name, inst.instance_id, Path(out_root))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
    return inst.instance_id, d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="scholl1993")
    ap.add_argument("--canon-dir", type=Path, default=CANON_B_DIR)
    ap.add_argument("--out", type=Path, default=EXACT_DIR)
    ap.add_argument("--ids", nargs="*", default=None, help="только эти экземпляры")
    ap.add_argument("--max-n", type=int, default=None, help="только экземпляры с n <= N")
    ap.add_argument("--min-n", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="не более N экземпляров (по порядку файлов)")
    ap.add_argument("--time-limit", type=float, default=90.0)
    ap.add_argument("--workers", type=int, default=4, help="параллельных экземпляров")
    ap.add_argument("--threads", type=int, default=1, help="потоков CP-SAT на экземпляр")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args(argv)
    paths = sorted((a.canon_dir / a.set).glob("*.yaml"))
    jobs = []
    for p in paths:
        if a.ids and p.stem not in a.ids:
            continue
        if a.skip_existing and out_path(a.set, p.stem, a.out).exists():
            continue
        inst = load_instance(p)
        if a.max_n is not None and inst.n > a.max_n:
            continue
        if a.min_n is not None and inst.n < a.min_n:
            continue
        jobs.append((inst.n, (a.set, p, a.time_limit, a.threads, str(a.out))))
    jobs.sort(key=lambda t: t[0])  # сначала малые
    jobs = [j for _, j in jobs]
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"задач: {len(jobs)}, workers={a.workers}, лимит {a.time_limit} с", flush=True)
    t0 = time.time()
    failed = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_one, j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                iid, d = f.result()
                print(f"[{time.time() - t0:7.0f}s] {iid:22s} {d['status']:8s} n={d['n_tasks']:4d} m={d['n_stations']} "
                      f"lb={d['lower_bound']} {d['method']} t={d['runtime']:.1f}", flush=True)
            except Exception:
                failed += 1
                print(f"ОШИБКА {j[1].stem}:\n{traceback.format_exc()}", flush=True)
    print(f"готово за {time.time() - t0:.0f} с, ошибок: {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
