"""Сборка индекса датасета, split и манифеста курсового проекта.

Вход: результаты очередей решения (data/reference_originals, data/reference_copies,
опционально data/extra_copies/reference). В индекс попадают только строки
status == OPTIMAL (модель corrected). TIME_LIMIT — не метка.

Split: групповой по родительской сети (все 38 сетей, даже если часть не решена —
их слоты пустуют без перетасовки), seed 42, стратификация по
(группа branching x группа размера), доли ~60/20/20 train/validation/test.
Split зависит только от структуры оригиналов, не от результатов обучения.
Дополнительно: 5 групповых folds внутри development (train+validation) для
подбора гиперпараметров, тот же seed.

Выход:
  data/processed/dataset_index.csv   (вне git)
  results/split.json                 (в git: протокол)
  results/manifest.json              (в git: протокол, хэши, версии)

Запуск из корня: .venv\\Scripts\\python.exe -m course.gnn.code.build_dataset
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import statistics
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version
from pathlib import Path

from .gsm_data import (DATA_DIR, PACKAGE_DIR, RESULTS_DIR, sha256_file,
                       structure_stats_ids)

from dtllm.tasks.gsm.canon.load import load_chain_file

SPLIT_SEED = 42
N_DEV_FOLDS = 5
PROPORTIONS = {"train": 0.6, "validation": 0.2, "test": 0.2}
BRANCH_BOUNDS = {"low": (None, 0.2), "mid": (0.2, 0.4), "high": (0.4, None)}

CANON_ORIGINALS_DIR = Path(__file__).resolve().parents[3] / "canon" / "A"

SOURCE_DIRS = [
    ("original", DATA_DIR / "reference_originals"),
    ("package_copy", DATA_DIR / "reference_copies"),
    ("course_copy", DATA_DIR / "extra_copies" / "reference"),
]
NOMINAL_TIME_LIMIT_S = {"original": 3600.0, "package_copy": 3600.0,
                        "course_copy": 300.0}


def time_limit_exceptions():
    """Фактические отступления от номинальных лимитов, без переписывания решений."""
    exceptions = {}
    for kind, directory in SOURCE_DIRS:
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            limit = record.get("time_limit_s")
            if limit is not None and float(limit) != NOMINAL_TIME_LIMIT_S[kind]:
                exceptions.setdefault(kind, {})[record["instance_id"]] = float(limit)
    return exceptions


INDEX_FIELDS = [
    "instance_id", "parent_chain", "kind", "split", "dev_fold",
    "cost", "log10_cost",
    "n_stages", "n_edges", "branching", "max_out_degree", "n_sources", "n_clients",
    "canon_file", "canon_sha256", "solution_file", "highs_version", "solved_at",
]


def branch_group(b: float) -> str:
    if b < 0.2:
        return "low"
    if b <= 0.4:
        return "mid"
    return "high"


def original_structures() -> dict[str, dict]:
    """Структура всех 38 оригиналов из canon/A (только для split/H2)."""
    out: dict[str, dict] = {}
    for p in sorted(CANON_ORIGINALS_DIR.glob("chain_*.yaml")):
        parent = p.stem.split("_")[1]
        chain = load_chain_file(p)
        ids = [s.id for s in chain.stages]
        stats = structure_stats_ids(ids, [(a, b) for a, b in chain.arcs])
        out[parent] = stats
    return out


def compute_split(structs: dict[str, dict]) -> dict[str, str]:
    """Стратифицированный групповой split 38 родителей, seed 42."""
    parents = sorted(structs)
    med = statistics.median(structs[p]["n_stages"] for p in parents)
    strata: dict[tuple[str, str], list[str]] = {}
    for p in parents:
        key = (branch_group(structs[p]["branching"]),
               "large" if structs[p]["n_stages"] > med else "small")
        strata.setdefault(key, []).append(p)
    rng = random.Random(SPLIT_SEED)
    split: dict[str, str] = {}
    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        n = len(ids)
        n_test = round(n * PROPORTIONS["test"])
        n_val = round(n * PROPORTIONS["validation"])
        if n >= 5:
            n_test = max(n_test, 1)
            n_val = max(n_val, 1)
        for i, pid in enumerate(ids):
            if i < n_test:
                split[pid] = "test"
            elif i < n_test + n_val:
                split[pid] = "validation"
            else:
                split[pid] = "train"
    return split


def compute_dev_folds(split: dict[str, str], structs: dict[str, dict]) -> dict[str, int]:
    """Групповые folds внутри development (train+validation), seed 42.

    Стратификация по группе branching: родители каждой группы раскладываются
    по folds по кругу после перемешивания.
    """
    rng = random.Random(SPLIT_SEED + 1)
    by_group: dict[str, list[str]] = {}
    for p, part in split.items():
        if part in ("train", "validation"):
            by_group.setdefault(branch_group(structs[p]["branching"]), []).append(p)
    folds: dict[str, int] = {}
    for g in sorted(by_group):
        ids = sorted(by_group[g])
        rng.shuffle(ids)
        for i, pid in enumerate(ids):
            folds[pid] = i % N_DEV_FOLDS
    return folds


def collect_instances(split: dict[str, str], folds: dict[str, int]) -> tuple[list[dict], list[dict]]:
    """Читает результаты очередей; возвращает (строки индекса OPTIMAL, отброшенные)."""
    rows: list[dict] = []
    dropped: list[dict] = []
    for kind, d in SOURCE_DIRS:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec["status"] != "OPTIMAL":
                dropped.append({"instance_id": rec["instance_id"], "kind": kind,
                                "status": rec["status"], "gap": rec.get("gap")})
                continue
            parent = rec["parent_chain"]
            canon_path = Path(rec["canon_file"])
            if not canon_path.is_absolute():
                canon_path = Path(__file__).resolve().parents[3] / canon_path
            chain = load_chain_file(canon_path)
            ids = [s.id for s in chain.stages]
            st = structure_stats_ids(ids, [(a, b) for a, b in chain.arcs])
            rows.append({
                "instance_id": rec["instance_id"],
                "parent_chain": parent,
                "kind": kind,
                "split": split[parent],
                "dev_fold": folds.get(parent, ""),
                "cost": rec["cost"],
                "log10_cost": __import__("math").log10(rec["cost"]),
                "n_stages": st["n_stages"],
                "n_edges": st["n_edges"],
                "branching": st["branching"],
                "max_out_degree": st["max_out_degree"],
                "n_sources": st["n_sources"],
                "n_clients": st["n_clients"],
                "canon_file": rec["canon_file"],
                "canon_sha256": rec["canon_sha256"],
                "solution_file": str(p.relative_to(DATA_DIR)).replace("\\", "/"),
                "highs_version": rec["highs_version"],
                "solved_at": rec["solved_at"],
            })
    rows.sort(key=lambda r: (r["parent_chain"], r["kind"], r["instance_id"]))
    return rows, dropped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-index", type=Path, default=DATA_DIR / "processed" / "dataset_index.csv")
    args = ap.parse_args()

    structs = original_structures()
    split = compute_split(structs)
    folds = compute_dev_folds(split, structs)
    rows, dropped = collect_instances(split, folds)

    args.out_index.parent.mkdir(parents=True, exist_ok=True)
    with args.out_index.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    split_doc = {
        "seed": SPLIT_SEED,
        "proportions": PROPORTIONS,
        "branch_groups": {k: v for k, v in BRANCH_BOUNDS.items()},
        "size_threshold_stages": statistics.median(s["n_stages"] for s in structs.values()),
        "assignment": {p: split[p] for p in sorted(split)},
        "dev_folds": {p: folds[p] for p in sorted(folds)},
        "counts_parents": {part: sum(1 for v in split.values() if v == part)
                           for part in ("train", "validation", "test")},
        "parent_structure": {p: {"n_stages": structs[p]["n_stages"],
                                 "branching": structs[p]["branching"],
                                 "branch_group": branch_group(structs[p]["branching"])}
                             for p in sorted(structs)},
    }
    (RESULTS_DIR / "split.json").write_text(
        json.dumps(split_doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    versions = {}
    for pkg in ("numpy", "pandas", "scikit-learn", "lightgbm", "torch",
                "torch-geometric", "highspy", "scipy", "pyyaml"):
        try:
            versions[pkg] = pkg_version(pkg)
        except Exception:
            versions[pkg] = None
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_sha256": "caa51fa9215868621e13a4b6fe8a3be4167dbd0a5d87b869f6e91bd3f8f28e03",
        "dataset_index_file": str(args.out_index.relative_to(DATA_DIR)).replace("\\", "/"),
        "dataset_index_sha256": sha256_file(args.out_index),
        "split_sha256": sha256_file(RESULTS_DIR / "split.json"),
        "label_policy": {"model": "corrected", "status": "OPTIMAL only",
                         "time_limit_s": {"originals": 3600, "package_copies": 3600,
                                          "course_copies": 300},
                         "time_limit_exceptions_s": time_limit_exceptions()},
        "counts_instances": {
            "total": len(rows),
            "by_kind": {k: sum(1 for r in rows if r["kind"] == k)
                        for k in ("original", "package_copy", "course_copy")},
            "by_split": {s: sum(1 for r in rows if r["split"] == s)
                         for s in ("train", "validation", "test")},
            "parents_with_instances": len({r["parent_chain"] for r in rows}),
            "dropped_non_optimal": len(dropped),
        },
        "dropped_instances": dropped,
        "feature_policy": {
            "allowed_raw_stage_fields": ["stage_time", "stage_cost", "avg_demand",
                                         "std_dev_demand", "service_level",
                                         "max_service_time", "stage_time_std"],
            "forbidden": ["edges/degrees/rel_depth/branching (структура)",
                          "GSM-агрегаты по графу (cum_cost, cum_std, max_time, coef)",
                          "S/SI/статус/стоимость решателя", "имена и порядок стадий",
                          "служебные поля копий (seed, rename)"],
        },
        "metrics": {"primary": "macro-MAE (среднее по родителям)",
                    "secondary": ["pooled MAE", "MAPE", "macro-MAPE"]},
        "seeds": [0, 1, 2, 3, 4],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": versions,
    }
    (RESULTS_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    print(f"индекс: {len(rows)} экземпляров, родителей с данными: "
          f"{manifest['counts_instances']['parents_with_instances']}/38")
    print(f"по частям: {manifest['counts_instances']['by_split']}")
    print(f"по типам: {manifest['counts_instances']['by_kind']}")
    print(f"отброшено не-OPTIMAL: {len(dropped)}")
    if dropped:
        for d in dropped:
            print(f"  dropped: {d['instance_id']} ({d['kind']}, {d['status']}, gap={d['gap']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
