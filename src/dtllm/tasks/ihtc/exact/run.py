"""Расчёт эталонов: снимок с решением, статусом, границей и проверкой валидатором.

    python -m dtllm.tasks.ihtc.exact.run                          # toy и small01-09, лимит 1800 с
    python -m dtllm.tasks.ihtc.exact.run FILE... --time-limit 60 --workers 4 --parallel 1

Снимки: derived/reference/C/exact/<имя>.json. Расчёт возобновляемый: готовый снимок с тем же
или большим лимитом (или OPTIMAL) и той же версией солвера пропускается. Правку самой модели
снимок не замечает: после неё запускать с --force.
"""

import argparse
import datetime
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from ..model import Instance
from ..paths import REFERENCE_C_DIR, SMALL_DIR, TOY_JSON, VALIDATOR_BINARY
from ..validator.run import run_validator
from .cpsat import SOLVER, solve

EXACT_DIR = REFERENCE_C_DIR / "exact"


def solve_file(path: Path, out_dir: Path, time_limit: float, workers: int, force: bool) -> dict:
    out = out_dir / f"{path.stem}.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if out.exists() and not force:
        old = json.loads(out.read_text())
        if old["instance_sha256"] == digest and old["solver"] == SOLVER and (
                old["status"] == "OPTIMAL" or old["time_limit"] >= time_limit):
            return old
    data = json.loads(path.read_text())
    instance = Instance(data)
    result = solve(instance, time_limit=time_limit, workers=workers)
    record = {
        "instance": path.stem, "instance_sha256": digest, "status": result.status, "value": result.value,
        "bound": result.bound, "gap": result.gap, "wall_time": round(result.wall_time, 2),
        "time_limit": time_limit, "workers": workers, "solver": SOLVER,
        "date": datetime.date.today().isoformat(), "solution": None, "evaluation": None, "validator": None,
    }
    if result.solution is not None:
        record["solution"] = result.solution.to_json(instance)
        record["evaluation"] = {"violations": result.evaluation.violations, "costs": result.evaluation.costs,
                                "total_cost": result.value}
        if VALIDATOR_BINARY.exists():
            check = run_validator(path, record["solution"])
            if check["total_violations"] or check["total_cost"] != result.value:
                raise RuntimeError(f"{path.stem}: валидатор не подтверждает решение: {check}")
            record["validator"] = {"total_violations": 0, "total_cost": check["total_cost"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    return record


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--time-limit", type=float, default=1800)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--parallel", type=int, default=1, help="процессов одновременно (не больше 4)")
    parser.add_argument("--out", type=Path, default=EXACT_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    files = args.files or [TOY_JSON, *sorted(SMALL_DIR.glob("small*.json"))]
    with ProcessPoolExecutor(max(1, min(4, args.parallel))) as pool:
        jobs = [pool.submit(solve_file, f, args.out, args.time_limit, args.workers, args.force) for f in files]
        for job in as_completed(jobs):
            r = job.result()
            print(f"{r['instance']}: {r['status']} value={r['value']} bound={r['bound']} "
                  f"time={r['wall_time']}", flush=True)


if __name__ == "__main__":
    main()
