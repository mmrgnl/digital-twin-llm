"""CLI точного эталона: derived/reference/A/exact/<model>/chain_NN.json.

Пример: .venv/bin/python -m dtllm.tasks.gsm.exact.run --model both --chains all --time-limit 600 --workers 4
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

from dtllm.tasks.gsm.canon.load import load_chain
from dtllm.tasks.gsm.exact.milp import DEFAULT_MAX_VARS, solve
from dtllm.tasks.gsm.paths import DERIVED_DIR

EXACT_DIR = DERIVED_DIR / "reference" / "A" / "exact"
MONCAYO_WS_DIR = DERIVED_DIR / "reference" / "A" / "moncayo" / "35min"


def out_path(model: str, chain_id: str):
    return EXACT_DIR / model / f"chain_{chain_id}.json"


def _warm(chain_id: str):
    p = MONCAYO_WS_DIR / f"chain_{chain_id}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return {"S": d["S"], "SI": d["SI"]}


def run_one(args) -> tuple[str, str, dict]:
    chain_id, model, time_limit, max_vars, use_ws = args
    chain = load_chain(chain_id)
    res = solve(chain, model, time_limit=time_limit, warm_start=_warm(chain_id) if use_ws else None,
                max_vars=max_vars)
    d = res.to_dict()
    d.update({"chain_id": chain_id, "n_stages": len(chain.stages), "time_limit": time_limit,
              "snapshot_date": datetime.date.today().isoformat(), "solver": "HiGHS"})
    p = out_path(model, chain_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
    return chain_id, model, d


def parse_chains(spec: list[str]) -> list[str]:
    if spec == ["all"]:
        return [f"{i:02d}" for i in range(1, 39)]
    return [f"{int(c):02d}" for c in spec]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["moncayo", "corrected", "both"], default="both")
    ap.add_argument("--chains", nargs="+", default=["all"])
    ap.add_argument("--time-limit", type=float, default=600.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-vars", type=int, default=DEFAULT_MAX_VARS)
    ap.add_argument("--no-warm-start", action="store_true")
    ap.add_argument("--skip-existing", action="store_true", help="не пересчитывать, если файл есть")
    a = ap.parse_args(argv)
    models = ["moncayo", "corrected"] if a.model == "both" else [a.model]
    chains = parse_chains(a.chains)
    sizes = {c: len(load_chain(c).stages) for c in chains}
    chains.sort(key=lambda c: sizes[c])  # сначала малые
    jobs = [(c, m, a.time_limit, a.max_vars, not a.no_warm_start) for c in chains for m in models
            if not (a.skip_existing and out_path(m, c).exists())]
    print(f"задач: {len(jobs)}, workers={a.workers}, лимит {a.time_limit} с", flush=True)
    t0 = time.time()
    failed = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_one, j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                c, m, d = f.result()
                cost = d["cost"]
                gap = d["gap"]
                print(f"[{time.time() - t0:7.0f}s] {c} {m:9s} {d['status']:13s} n={d['n_stages']:5d} "
                      f"vars={d['n_vars']:8d} cost={cost if cost is None else format(cost, '.4f')} "
                      f"gap={gap if gap is None else format(gap, '.3e')} t={d['runtime']:.1f}", flush=True)
            except Exception:
                failed += 1
                print(f"ОШИБКА {j[0]} {j[1]}:\n{traceback.format_exc()}", flush=True)
    print(f"готово за {time.time() - t0:.0f} с, ошибок: {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
