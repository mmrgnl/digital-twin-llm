"""Очередь 3: новые возмущённые копии всех решённых родителей (курсовой проект).

Генератор: dtllm.tasks.gsm.perturb.perturb_chain_full (версия 1, как у пакета).
Seed публичный: sha256("course:<parent>:<k>"), k_start=100 (отдельный диапазон
от готовых копий пакета с k=0,1). Родители — только сети, чей оригинал решён до
OPTIMAL в нашей очереди 1 (копии нерешённых родителей всё равно не вошли бы в
датасет: родитель входит только с OPTIMAL-оригиналом).

Протокол: 4 копии на родителя, лимит 300 с на кандидата, 4 worker-а, одна серия,
конфиг фиксируется и хэшируется до запуска (config.json), повторной подгонки нет.
В датасет попадут только OPTIMAL.

Выход (вне git):
  data/extra_copies/canon/<copy_id>.yaml
  data/extra_copies/reference/<copy_id>.json   (формат записи = solve_queue)
  data/extra_copies/config.json, summary.csv

Запуск: .venv\\Scripts\\python.exe -m course.gnn.code.queue3_copies
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .gsm_data import DATA_DIR, REPO_ROOT, sha256_file
from .solve_queue import MODEL

EXTRA_DIR = DATA_DIR / "extra_copies"
CANON_OUT = EXTRA_DIR / "canon"
REF_OUT = EXTRA_DIR / "reference"
ORIGINALS_REF = DATA_DIR / "reference_originals"

CONFIG = {
    "version": 1,
    "seed_scheme": 'sha256("course:<parent>:<k>")',
    "k_start": 100,
    "copies_per_parent": 4,
    "time_limit_s": 300.0,
    "workers": 4,
    "parents": "все с OPTIMAL-оригиналом из очереди 1",
}


def _job(args) -> dict:
    parent, k, time_limit = args
    from dtllm.tasks.gsm.canon.convert import dump_chain
    from dtllm.tasks.gsm.canon.load import chain_from_data, load_chain_file
    from dtllm.tasks.gsm.exact.milp import solve
    from dtllm.tasks.gsm.model.evaluate import evaluate
    from dtllm.tasks.gsm.perturb import map_solution, perturb_chain_full

    seed = int(hashlib.sha256(f"course:{parent}:{k}".encode()).hexdigest()[:16], 16)
    orig_path = REPO_ROOT / "canon" / "A" / f"chain_{parent}.yaml"
    orig = yaml.safe_load(orig_path.read_text(encoding="utf-8"))
    data, rename = perturb_chain_full(orig, seed)
    cid = data["chain_id"]
    ref_path = REF_OUT / f"{cid}.json"
    canon_path = CANON_OUT / f"{cid}.yaml"
    if ref_path.exists():
        return {"instance_id": cid, "parent_chain": parent, "k": k, "status": "SKIPPED"}

    chain = chain_from_data(data)
    base = json.loads((ORIGINALS_REF / f"chain_{parent}.json").read_text(encoding="utf-8"))
    ws = map_solution({"S": base["S"], "SI": base["SI"]}, rename)
    ws = ws if evaluate(chain, ws, "corrected").feasible else None
    t0 = time.time()
    res = solve(chain, model=MODEL, time_limit=time_limit, threads=1,
                warm_start=ws)
    canon_path.parent.mkdir(parents=True, exist_ok=True)
    canon_path.write_text(dump_chain(data), encoding="utf-8", newline="\n")
    record = {
        "instance_id": cid,
        "kind": "course_copy",
        "parent_chain": parent,
        "k": k,
        "seed": seed,
        "canon_file": str(canon_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "canon_sha256": sha256_file(canon_path),
        "model": MODEL,
        "time_limit_s": time_limit,
        "status": res.status,
        "cost": res.cost,
        "best_bound": res.best_bound,
        "gap": res.gap,
        "runtime_s": res.runtime,
        "n_vars": res.n_vars,
        "n_stages": len(chain.stages),
        "highs_version": res.highs_version,
        "reason": res.reason,
        "S": res.S,
        "SI": res.SI,
        "warm_start_used": res.warm_start_used,
        "solved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wall_s": time.time() - t0,
    }
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ref_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, ref_path)
    return {"instance_id": cid, "parent_chain": parent, "k": k, "status": res.status,
            "cost": res.cost, "runtime_s": round(res.runtime, 1)}


def main() -> int:
    parents = sorted(p.stem.split("_")[1] for p in ORIGINALS_REF.glob("chain_*.json")
                     if json.loads(p.read_text(encoding="utf-8"))["status"] == "OPTIMAL")
    cfg = dict(CONFIG)
    cfg["parents"] = parents
    cfg["config_sha256"] = hashlib.sha256(
        json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    (EXTRA_DIR / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"родителей: {len(parents)}; кандидатов: {len(parents) * cfg['copies_per_parent']}; "
          f"config sha256: {cfg['config_sha256'][:16]}...", flush=True)

    jobs = [(p, cfg["k_start"] + i, cfg["time_limit_s"])
            for p in parents for i in range(cfg["copies_per_parent"])]
    rows = []
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=cfg["workers"]) as ex:
        futs = {ex.submit(_job, j): j for j in jobs}
        for fut in as_completed(futs):
            done += 1
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001
                r = {"instance_id": "?", "parent_chain": futs[fut][0], "k": futs[fut][1],
                     "status": f"ОШИБКА {type(e).__name__}: {e}"}
            rows.append(r)
            print(f"[{done}/{len(jobs)}] {r['parent_chain']}/k{r['k']} {r['instance_id']}: "
                  f"{r['status']}" + (f" cost={r['cost']:.2f}" if r.get("cost") else ""), flush=True)
    with (EXTRA_DIR / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["instance_id", "parent_chain", "k", "status", "cost", "runtime_s"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["parent_chain"], r["k"])):
            w.writerow(r)
    n_opt = sum(1 for r in rows if r["status"] == "OPTIMAL")
    print(f"готово за {time.time() - t0:.0f} с; OPTIMAL {n_opt}/{len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
