"""Сетка размеров: доля задач с доказанным оптимумом, время и доля нетривиальных задач.

    python -m dtllm.tasks.ihtc.generate.grid run [--patients 6 10 14 20] [--days 7 14] [--rooms 2 4]
        [--seeds 5] [--time-limit 300] [--workers 4] [--parallel 2]
    python -m dtllm.tasks.ihtc.generate.grid summary

Результаты (возобновляемые): derived/reference/C/grid/<ячейка>_s<seed>.json.
Правку модели или генератора готовые файлы не замечают: после неё считать в новый каталог (--out).
Seed-ы открытые (отладочные), это не выборки tune/validation/test.
"""

import argparse
import json
import os
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from ..exact.cpsat import SOLVER, solve
from ..model import Instance, evaluate
from ..model.greedy import greedy, greedy_best
from ..paths import REFERENCE_C_DIR
from .generator import GenParams, generate

GRID_DIR = REFERENCE_C_DIR / "grid"
SEED_BASE = 1000


def run_one(params: GenParams, seed: int, time_limit: float, workers: int, out_dir: Path) -> dict:
    out = out_dir / f"p{params.patients:02d}_d{params.days:02d}_r{params.rooms}_s{seed}.json"
    if out.exists():
        old = json.loads(out.read_text())
        if old["solver"] == SOLVER and (old["status"] == "OPTIMAL" or old["time_limit"] >= time_limit):
            return old
    record = {"params": asdict(params), "seed": seed, "time_limit": time_limit, "workers": workers, "solver": SOLVER}
    try:
        generated = generate(seed, params)
    except ValueError:
        record["status"] = "NOT_GENERATED"
    else:
        instance = Instance(generated.data)
        result = solve(instance, time_limit=time_limit, workers=workers)
        plain = evaluate(instance, greedy(instance))
        record |= {"attempt": generated.attempt, "status": result.status, "value": result.value,
                   "bound": result.bound, "gap": result.gap, "wall_time": round(result.wall_time, 2),
                   "greedy": plain.total_cost if plain.feasible else None,
                   "greedy30": greedy_best(instance, 30)[0], "instance": generated.data}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record), encoding="utf-8")
    os.replace(tmp, out)
    return record


def summarize(out_dir: Path = GRID_DIR) -> str:
    cells: dict[tuple, list] = {}
    for path in sorted(out_dir.glob("*.json")):
        r = json.loads(path.read_text())
        cells.setdefault((r["params"]["patients"], r["params"]["days"], r["params"]["rooms"]), []).append(r)
    lines = ["| пациентов | дней | палат | задач | OPTIMAL за 60 с | OPTIMAL за 300 с | медиана времени, с | "
             "жадный не берёт оптимум | 30 жадных не берут | отклонено попыток |", "|" + "---|" * 10]
    for key, records in sorted(cells.items()):
        made = [r for r in records if r["status"] != "NOT_GENERATED"]
        optimal = [r for r in made if r["status"] == "OPTIMAL"]
        fast = sum(r["wall_time"] <= 60 for r in optimal)
        median = f"{statistics.median(r['wall_time'] for r in made):.1f}" if made else "-"
        hard = sum(r["greedy"] != r["value"] for r in optimal)
        hard30 = sum(r["greedy30"] != r["value"] for r in optimal)
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {len(made)} | {fast} | {len(optimal)} | {median} | "
                     f"{hard}/{len(optimal)} | {hard30}/{len(optimal)} | {sum(r['attempt'] for r in made)} |")
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("run", "summary"))
    parser.add_argument("--patients", type=int, nargs="+", default=[6, 10, 14, 20])
    parser.add_argument("--days", type=int, nargs="+", default=[7, 14])
    parser.add_argument("--rooms", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--time-limit", type=float, default=300)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--out", type=Path, default=GRID_DIR)
    args = parser.parse_args(argv)
    if args.command == "run":
        jobs_args = [(GenParams(p, d, r), SEED_BASE + i) for p in args.patients for d in args.days
                     for r in args.rooms for i in range(args.seeds)]
        with ProcessPoolExecutor(max(1, min(4, args.parallel))) as pool:
            jobs = {pool.submit(run_one, p, s, args.time_limit, args.workers, args.out): (p, s) for p, s in jobs_args}
            for job in as_completed(jobs):
                r, (p, s) = job.result(), jobs[job]
                print(f"p={p.patients} d={p.days} r={p.rooms} s={s}: {r['status']} {r.get('value')} "
                      f"{r.get('wall_time')}", flush=True)
    print(summarize(args.out))


if __name__ == "__main__":
    main()
