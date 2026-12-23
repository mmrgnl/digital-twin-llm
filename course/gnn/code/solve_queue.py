"""Очереди точного решения (HiGHS, модель corrected) для курсового проекта.

Очередь originals: все 38 оригиналов из canon/A репозитория ->
    course/gnn/data/reference_originals/chain_NN.json
Очередь copies: 34 копии из пакета коллеги (data/package/derived/canon/A_perturbed) ->
    course/gnn/data/reference_copies/<copy_id>.json

Каждый экземпляр — отдельный JSON (атомарная запись), очередь возобновляемая:
существующие файлы проверяются по instance_id, модели и SHA-256 канона. OPTIMAL
можно использовать повторно при другом лимите; TIME_LIMIT, INFEASIBLE и
NOT_ATTEMPTED — только при том же лимите. Неизвестный статус отклоняется.
Только модель corrected.

Запуск из корня репозитория:
    .venv\\Scripts\\python.exe -m course.gnn.code.solve_queue --queue originals --time-limit 3600 --workers 4
    .venv\\Scripts\\python.exe -m course.gnn.code.solve_queue --queue copies --time-limit 3600 --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
COURSE_DIR = REPO_ROOT / "course" / "gnn"
DATA_DIR = COURSE_DIR / "data"
PACKAGE_DIR = DATA_DIR / "package"
CANON_A_DIR = REPO_ROOT / "canon" / "A"
COPIES_CANON_DIR = PACKAGE_DIR / "derived" / "canon" / "A_perturbed"
SOLUTIONS_INDEX = PACKAGE_DIR / "tables" / "solutions_index.csv"

OUT_DIRS = {
    "originals": DATA_DIR / "reference_originals",
    "copies": DATA_DIR / "reference_copies",
}

MODEL = "corrected"
NON_OPTIMAL_STATUSES = {"TIME_LIMIT", "INFEASIBLE", "NOT_ATTEMPTED"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _copy_parents() -> dict[str, str]:
    """copy_id -> parent_chain по solutions_index.csv пакета."""
    import csv

    parents: dict[str, str] = {}
    with SOLUTIONS_INDEX.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["kind"] == "copy" and row["copy_id"]:
                parents[row["copy_id"]] = row["parent_chain"]
    return parents


def _can_reuse(task: dict, time_limit: float, out_path: Path) -> bool:
    """Проверяет происхождение существующего JSON перед пропуском задачи."""
    if not out_path.exists():
        return False
    try:
        record = json.loads(out_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"не читается существующее решение {out_path}") from exc
    expected = {
        "instance_id": task["instance_id"],
        "model": MODEL,
        "canon_sha256": _sha256(Path(task["canon_path"])),
    }
    mismatches = [key for key, value in expected.items() if record.get(key) != value]
    if mismatches:
        raise ValueError(f"{out_path}: не совпадают поля {', '.join(mismatches)}")
    status = record.get("status")
    if status == "OPTIMAL":
        return True
    if status not in NON_OPTIMAL_STATUSES:
        raise ValueError(f"{out_path}: отсутствующий или неизвестный status {status!r}")
    return float(record.get("time_limit_s", -1)) == float(time_limit)


def build_tasks(queue: str) -> list[dict]:
    """Список задач очереди: instance_id, kind, parent_chain, canon_path."""
    tasks: list[dict] = []
    if queue == "originals":
        for p in sorted(CANON_A_DIR.glob("chain_*.yaml")):
            iid = p.stem  # chain_NN
            tasks.append({"instance_id": iid, "kind": "original",
                          "parent_chain": iid.split("_")[1], "canon_path": str(p)})
    elif queue == "copies":
        parents = _copy_parents()
        for p in sorted(COPIES_CANON_DIR.glob("cp*.yaml")):
            iid = p.stem
            parent = parents.get(iid)
            if parent is None:
                raise RuntimeError(f"копия {iid} не найдена в solutions_index.csv")
            tasks.append({"instance_id": iid, "kind": "package_copy",
                          "parent_chain": parent, "canon_path": str(p)})
    else:
        raise ValueError(f"неизвестная очередь: {queue!r}")
    return tasks


def _solve_one(task: dict, time_limit: float, out_dir: str) -> dict:
    """Решает один экземпляр и пишет JSON. Возвращает краткий итог."""
    from dtllm.tasks.gsm.canon.load import load_chain_file
    from dtllm.tasks.gsm.exact.milp import solve

    out_path = Path(out_dir) / f"{task['instance_id']}.json"
    if _can_reuse(task, time_limit, out_path):
        return {"instance_id": task["instance_id"], "status": "SKIPPED"}

    canon_path = Path(task["canon_path"])
    chain = load_chain_file(canon_path)
    t0 = time.time()
    res = solve(chain, model=MODEL, time_limit=time_limit, threads=1)
    wall = time.time() - t0

    record = {
        "instance_id": task["instance_id"],
        "kind": task["kind"],
        "parent_chain": task["parent_chain"],
        "canon_file": os.path.relpath(canon_path, REPO_ROOT).replace("\\", "/"),
        "canon_sha256": _sha256(canon_path),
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
        "solved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wall_s": wall,
    }
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return {"instance_id": task["instance_id"], "status": res.status,
            "cost": res.cost, "runtime_s": round(res.runtime, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", choices=sorted(OUT_DIRS), required=True)
    ap.add_argument("--time-limit", type=float, default=3600.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="только указанные instance_id")
    args = ap.parse_args()

    out_dir = OUT_DIRS[args.queue]
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(args.queue)
    if args.only:
        tasks = [t for t in tasks if t["instance_id"] in set(args.only)]
    pending = [t for t in tasks if not _can_reuse(
        t, args.time_limit, out_dir / f"{t['instance_id']}.json")]
    print(f"очередь {args.queue}: всего {len(tasks)}, к решению {len(pending)}, "
          f"лимит {args.time_limit} с, workers {args.workers}", flush=True)
    if not pending:
        return 0

    done = 0
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_solve_one, t, args.time_limit, str(out_dir)): t for t in pending}
        for fut in as_completed(futs):
            t = futs[fut]
            done += 1
            try:
                r = fut.result()
                print(f"[{done}/{len(pending)}] {r['instance_id']}: {r['status']}"
                      + (f" cost={r['cost']:.2f} ({r['runtime_s']} с)" if r.get("cost") is not None else ""),
                      flush=True)
            except Exception as e:  # noqa: BLE001 — очередь не должна падать из-за одного экземпляра
                print(f"[{done}/{len(pending)}] {t['instance_id']}: ОШИБКА {type(e).__name__}: {e}", flush=True)
    print(f"готово за {time.time() - t_start:.0f} с", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
