"""Копии с фильтром, эталоны копий (CP-SAT с доказательством), сводки, манифест, публичный split_B.yaml.

Этапы (каждый возобновляемый, готовые файлы пропускаются):
1. `run_copies`: для каждой ячейки (часть, исходный экземпляр, номер копии) до `max_attempts` попыток:
   возмущение, точный CP-SAT копии (лимит времени), фильтр. Попытка, где оптимум не доказан, отбрасывается.
   Принятая копия пишется вместе с эталоном (решение, статус OPTIMAL, границы, версия солвера, дата) и
   журналом попыток (ячейка).
2. `build_summaries`: `derived/reference/B/perturbed_summary.csv` (без test) и `<closed>/test_summary.csv`.
3. `finalize`: `<closed>/manifest.json`, его sha256 и публичный `experiments/salbp/split_B.yaml`.

Эталон копии = её доказанный оптимум. Отдельного второго солвера в B нет (только CP-SAT); независимая
проверка копии: решение проходит оценщик, а нижняя граница и оптимум совпадают (`status == OPTIMAL`).
Модуль недоступен агенту: он читает закрытую папку и приватные seed-ы.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import secrets
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import ortools
import yaml

from dtllm.tasks.salbp.canon.convert import dump_yaml
from dtllm.tasks.salbp.canon.load import instance_from_dict, load_instance
from dtllm.tasks.salbp.exact.cpsat import solve
from dtllm.tasks.salbp.model.evaluate import evaluate
from dtllm.tasks.salbp.model.graph import order_strength
from dtllm.tasks.salbp.paths import REPO_ROOT, SPLIT_B_YAML
from dtllm.tasks.salbp.perturb import PerturbParams, check_copy, derive_seed, perturb_instance_full
from dtllm.tasks.salbp.perturb.filter import LEVELS
from dtllm.tasks.salbp.split.assign import (
    COPIES_PER_UNIT, PARTS, SPLIT_SEED, Assignment, assign_parts, graph_of, select_units,
)
from dtllm.tasks.salbp.split.layout import (
    Layout, original_canon_path, sha256_file, slot_key, write_json,
)

TIME_LIMIT = 60.0
MAX_ATTEMPTS = 6
MANIFEST_VERSION = 1
SUMMARY_COLS = ["copy_id", "part", "parent_instance", "set", "n_tasks", "cycle_time", "m_star", "parent_m_star",
                "lower_bound", "status", "method", "runtime", "attempts", "target_level", "filter_level",
                "filter_passed", "heuristic_gap", "order_strength"]


def read_originals_summary(layout: Layout) -> list[dict]:
    """Строки exact_summary.csv: открытые и (после `seal`) закрытые строки test-графов."""
    rows: list[dict] = []
    for path in (layout.originals_ref / "exact_summary.csv", layout.closed_summary_path):
        if path.exists():
            with path.open() as f:
                rows += list(csv.DictReader(f))
    return rows


def seal_originals(layout: Layout, units: list[dict], a: Assignment) -> dict:
    """Вынести из derived/ в закрытую папку эталоны, строки сводки и журналы test-графов (идемпотентно).

    Переносятся файлы `exact/<набор>/<экземпляр>.json` всех экземпляров test-графов, их строки из
    exact_summary.csv (в закрытый exact_summary.csv) и журналы запусков B1 (в них перечислены все экземпляры).
    """
    test_graphs = set(a.parts["test"])
    moved = {"files": 0, "rows": 0, "logs": 0}
    pub_csv = layout.originals_ref / "exact_summary.csv"
    if pub_csv.exists():
        with pub_csv.open() as f:
            reader = csv.DictReader(f)
            fields, rows = reader.fieldnames, list(reader)
        sealed = [r for r in rows if graph_of(r["set"], r["instance_id"]) in test_graphs]
        keep = [r for r in rows if graph_of(r["set"], r["instance_id"]) not in test_graphs]
        if sealed:
            layout.closed_originals.mkdir(parents=True, exist_ok=True)
            layout.closed.chmod(0o700)
            old = []
            if layout.closed_summary_path.exists():
                with layout.closed_summary_path.open() as f:
                    old = list(csv.DictReader(f))
            with layout.closed_summary_path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(old + sealed)
            with pub_csv.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(keep)
            moved["rows"] = len(sealed)
    for set_dir in sorted((layout.originals_ref / "exact").glob("*")):
        for p in sorted(set_dir.glob("*.json")):
            if graph_of(set_dir.name, p.stem) in test_graphs:
                dst = layout.closed_originals / "exact" / set_dir.name / p.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                p.replace(dst)
                moved["files"] += 1
    for log in sorted(layout.originals_ref.glob("run_*.log")):
        dst = layout.closed_originals / "logs" / log.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        log.replace(dst)
        moved["logs"] += 1
    return moved


def make_selection(layout: Layout | None = None) -> tuple[list[dict], Assignment]:
    """Выбор исходных экземпляров и разбиение (детерминированно по публичному seed и сводке эталонов)."""
    layout = layout or Layout.default()
    rows = read_originals_summary(layout)
    from dtllm.tasks.salbp.split.assign import SCHOLL_N_RANGE, eligible
    os_map: dict[str, float] = {}
    for r in rows:
        if eligible(r) and (r["set"] == "otto2013_n20" or (
                r["set"] == "scholl1993" and SCHOLL_N_RANGE[0] <= int(r["n_tasks"]) <= SCHOLL_N_RANGE[1])):
            os_map[r["instance_id"]] = order_strength(load_instance(original_canon_path(r["set"], r["instance_id"])))
    units = select_units([r for r in rows if r["instance_id"] in os_map], os_map)
    return units, assign_parts(units)


def list_slots(units: list[dict], a: Assignment) -> list[dict]:
    slots = []
    for u in units:
        part = a.part_of(u["graph"])
        for k in range(COPIES_PER_UNIT[part]):
            slots.append({"part": part, "unit": u["unit_id"], "set": u["set"], "k": k,
                          "key": slot_key(part, u["unit_id"], k), "hard": u["hard"]})
    return slots


def public_base_seed(part: str, unit: str, k: int) -> int:
    return int(hashlib.sha256(f"{SPLIT_SEED}:{part}:{unit}:{k}".encode()).hexdigest()[:16], 16)


def load_private_seeds(layout: Layout, slots: list[dict]) -> dict[str, int]:
    """Приватные базовые seed-ы test: создаются один раз (secrets.randbits(64)), права 0600, папка 0700."""
    layout.closed.mkdir(parents=True, exist_ok=True)
    layout.closed.chmod(0o700)
    seeds = json.loads(layout.seeds_path.read_text()) if layout.seeds_path.exists() else {}
    taken = {int(v) for v in seeds.values()}
    changed = False
    for s in slots:
        if s["part"] == "test" and s["key"] not in seeds:
            v = secrets.randbits(64)
            while v in taken:
                v = secrets.randbits(64)
            seeds[s["key"]] = v
            taken.add(v)
            changed = True
    if changed:
        write_json(layout.seeds_path, seeds)
    if layout.seeds_path.exists():
        layout.seeds_path.chmod(0o600)
    return seeds


def choose_attempt(results: list, target: str) -> tuple[int | None, str]:
    """Индекс принятой попытки и достигнутый уровень. results: список FilterResult (None у отброшенных)."""
    order = [target] + [lv for lv in ("memory_only", "relaxed") if LEVELS.index(lv) > LEVELS.index(target)]
    for lv in order:
        for i, fr in enumerate(results):
            if fr is not None and fr.passes(lv):
                return i, lv
    return None, ""


def run_slot(job: dict) -> dict:
    """Рабочая функция процесса: все попытки одной ячейки; пишет файлы, возвращает краткий итог."""
    layout = Layout(Path(job["public_canon"]), Path(job["public_ref"]), Path(job["closed"]), Path(job["originals_ref"]))
    part, unit, k = job["part"], job["unit"], job["k"]
    params = PerturbParams(**{**asdict(PerturbParams()), **job.get("params", {})})
    orig_path = original_canon_path(job["set"], unit)
    orig_data = yaml.safe_load(orig_path.read_text(encoding="utf-8"))
    ref = json.loads(layout.original_ref_path(job["set"], unit).read_text())
    orig_solution = {i + 1: s for i, s in enumerate(ref["assignment"])}
    target = "full" if job["hard"] else "memory_only"
    attempts, kept, frs = [], [], []
    t0 = time.time()
    for j in range(job["max_attempts"]):
        seed = derive_seed(job["base_seed"], j)
        data, rename = perturb_instance_full(orig_data, seed, params)
        inst = instance_from_dict(data)
        res = solve(inst, time_limit=job["time_limit"], num_workers=1)
        fr = check_copy(inst, rename, orig_solution, res)
        rec = {"attempt": j, "seed_id": data["source"]["perturbation"]["seed_id"], "copy_id": data["instance_id"],
               "status": res.status, "n_stations": res.n_stations, "runtime": round(res.runtime, 2),
               "filter": fr.to_dict()}
        attempts.append(rec)
        kept.append((seed, data, rename, res))
        frs.append(fr if fr.proven else None)
        if fr.passes(target):
            break
    accepted, level = choose_attempt(frs, target)
    if accepted is None:
        return {"key": job["key"], "part": part, "ok": False, "error": "ни в одной попытке нет доказанного оптимума"}
    seed, data, rename, res = kept[accepted]
    fr = frs[accepted]
    copy_id = data["instance_id"]
    canon_path = layout.canon_path(part, copy_id)
    canon_path.parent.mkdir(parents=True, exist_ok=True)
    canon_path.write_text(dump_yaml(data), encoding="utf-8", newline="\n")
    inst = load_instance(canon_path)  # проверка записанного файла схемой и загрузчиком
    assert evaluate(inst, res.assignment).n_stations == res.n_stations
    d = res.to_dict()
    d.update({"copy_id": copy_id, "parent_instance": unit, "part": part, "n_tasks": inst.n,
              "cycle_time": inst.cycle_time, "time_limit": job["time_limit"], "threads": 1})
    write_json(layout.ref_path(part, copy_id), d)
    slot = {"key": job["key"], "part": part, "parent_instance": unit, "set": job["set"], "k": k,
            "copy_id": copy_id, "base_seed": job["base_seed"], "seed": seed,
            "seed_id": data["source"]["perturbation"]["seed_id"], "attempts_total": len(attempts),
            "accepted_attempt": accepted, "target_level": target, "filter_level": level,
            "filter_passed": fr.passes(target), "rename": {str(a): b for a, b in rename.items()},
            "attempts": attempts, "perturb_params": params.to_dict(), "seconds": round(time.time() - t0, 1)}
    write_json(layout.slot_path(part, job["key"]), slot)
    return {"key": job["key"], "part": part, "ok": True, "attempts": len(attempts), "filter_level": level,
            "target": target}


def run_copies(layout: Layout, units: list[dict], a: Assignment, *, workers: int = 5,
               time_limit: float = TIME_LIMIT, max_attempts: int = MAX_ATTEMPTS,
               parts: tuple[str, ...] = PARTS, only: tuple[str, ...] | None = None, params: dict | None = None) -> int:
    slots = [s for s in list_slots(units, a) if s["part"] in parts and (not only or s["unit"] in only)]
    private = load_private_seeds(layout, slots) if "test" in parts else {}
    n_of = {u["unit_id"]: u["n_tasks"] for u in units}
    jobs = []
    for s in slots:
        if layout.slot_path(s["part"], s["key"]).exists():
            continue
        base = private[s["key"]] if s["part"] == "test" else public_base_seed(s["part"], s["unit"], s["k"])
        jobs.append({**s, "base_seed": base, "public_canon": str(layout.public_canon),
                     "public_ref": str(layout.public_ref), "closed": str(layout.closed),
                     "originals_ref": str(layout.originals_ref), "time_limit": time_limit,
                     "max_attempts": max_attempts, "params": params or {}})
    jobs.sort(key=lambda j: -n_of[j["unit"]])
    print(f"ячеек к расчёту: {len(jobs)} из {len(slots)}, workers={workers}, лимит {time_limit} с", flush=True)
    failed, t0 = 0, time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_slot, j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
                if not r["ok"]:
                    failed += 1
                    print(f"ОШИБКА {j['part']} (ячейка): {r['error']}", flush=True)
                elif j["part"] == "test":  # про test без имён экземпляров
                    print(f"[{time.time() - t0:6.0f}s] test: ячейка готова", flush=True)
                else:
                    print(f"[{time.time() - t0:6.0f}s] {r['key']} попыток={r['attempts']} "
                          f"фильтр={r['filter_level']} (цель {r['target']})", flush=True)
            except Exception:
                failed += 1
                print(f"ОШИБКА {j['part']}:\n{traceback.format_exc() if j['part'] != 'test' else 'см. код'}", flush=True)
    print(f"копии готовы за {time.time() - t0:.0f} с, ошибок: {failed}", flush=True)
    return failed


def iter_slots(layout: Layout, units: list[dict], a: Assignment, parts: tuple[str, ...] = PARTS):
    for s in list_slots(units, a):
        if s["part"] not in parts:
            continue
        p = layout.slot_path(s["part"], s["key"])
        if p.exists():
            yield json.loads(p.read_text())


def summary_rows(layout: Layout, units: list[dict], a: Assignment, parts: tuple[str, ...]) -> list[dict]:
    m_star = {u["unit_id"]: u["m_star"] for u in units}
    rows = []
    for sl in iter_slots(layout, units, a, parts):
        part, cid = sl["part"], sl["copy_id"]
        inst = load_instance(layout.canon_path(part, cid))
        ref = json.loads(layout.ref_path(part, cid).read_text())
        att = sl["attempts"][sl["accepted_attempt"]]
        rows.append({
            "copy_id": cid, "part": part, "parent_instance": sl["parent_instance"], "set": sl["set"],
            "n_tasks": inst.n, "cycle_time": inst.cycle_time, "m_star": ref["n_stations"],
            "parent_m_star": m_star[sl["parent_instance"]], "lower_bound": ref["lower_bound"],
            "status": ref["status"], "method": ref["method"], "runtime": ref["runtime"],
            "attempts": sl["attempts_total"], "target_level": sl["target_level"],
            "filter_level": sl["filter_level"], "filter_passed": sl["filter_passed"],
            "heuristic_gap": att["filter"]["b_heuristic_gap"], "order_strength": round(order_strength(inst), 3),
        })
    rows.sort(key=lambda r: (r["part"], r["parent_instance"], r["copy_id"]))
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLS)
        w.writeheader()
        w.writerows(rows)


def aggregate(rows: list[dict]) -> dict:
    return {"copies": len(rows),
            "optimal": sum(r["status"] == "OPTIMAL" for r in rows),
            "closed_by_bound": sum(r["method"] == "bound" for r in rows),
            "filter_passed": sum(bool(r["filter_passed"]) for r in rows),
            "level_full": sum(r["filter_level"] == "full" for r in rows),
            "level_memory_only": sum(r["filter_level"] == "memory_only" for r in rows),
            "level_relaxed": sum(r["filter_level"] == "relaxed" for r in rows),
            "heuristic_not_optimal": sum((r["heuristic_gap"] or 0) > 0 for r in rows),
            "attempts_total": sum(r["attempts"] for r in rows)}


def build_summaries(layout: Layout, units: list[dict], a: Assignment) -> dict:
    pub = summary_rows(layout, units, a, ("tune", "validation"))
    _write_csv(layout.originals_ref / "perturbed_summary.csv", pub)
    tst = summary_rows(layout, units, a, ("test",))
    if layout.closed.exists() or tst:
        _write_csv(layout.closed / "test_summary.csv", tst)
    out = {p: aggregate([r for r in pub if r["part"] == p]) for p in ("tune", "validation")}
    out["test"] = aggregate(tst)  # для test только агрегаты
    return out


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def build_manifest(layout: Layout, units: list[dict], a: Assignment) -> dict:
    originals = {u["unit_id"]: sha256_file(original_canon_path(u["set"], u["unit_id"])) for u in units}
    copies = {}
    for sl in iter_slots(layout, units, a):
        copies[sl["copy_id"]] = {"part": sl["part"], "parent_instance": sl["parent_instance"], "k": sl["k"],
                                 "sha256": sha256_file(layout.canon_path(sl["part"], sl["copy_id"]))}
    return {
        "version": MANIFEST_VERSION, "date": datetime.date.today().isoformat(),
        "public_split_seed": a.seed, "assignment_draws": a.draws, "parts": a.parts,
        "units": {u["unit_id"]: {"part": a.part_of(u["graph"]), "graph": u["graph"]} for u in units},
        "perturb_params": PerturbParams().to_dict(), "time_limit": TIME_LIMIT, "max_attempts": MAX_ATTEMPTS,
        "code": {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
                 "dtllm": "0.1.0", "ortools": ortools.__version__, "python": sys.version.split()[0]},
        "originals_sha256": dict(sorted(originals.items())),
        "copies": dict(sorted(copies.items())),
    }


def ensure_public_ids(layout: Layout, test_unit_ids: list[str]) -> dict[str, str]:
    """Нейтральные публичные id test-единиц: `t-` + 8 hex от приватной соли и id единицы.

    В публичном `split_B.yaml` ключ test-единицы не должен содержать такт (по id `arc83_c3786` виден такт и
    граф-такт). Соль и соответствие лежат только в закрытой папке (`public_ids.json`, права 0600); файл создаётся
    один раз и дополняется, существующие записи не меняются. Возвращает `unit_id -> public_id`.
    """
    doc = json.loads(layout.public_ids_path.read_text()) if layout.public_ids_path.exists() else {}
    salt = doc.setdefault("salt", secrets.token_hex(16))
    ids = doc.setdefault("ids", {})
    taken = set(ids.values())
    changed = not layout.public_ids_path.exists()
    for uid in sorted(test_unit_ids):
        if uid in ids:
            continue
        pid = "t-" + hashlib.sha256(f"{salt}:{uid}".encode()).hexdigest()[:8]
        while pid in taken:   # коллизия 32-битного префикса: удлиняем
            pid = "t-" + hashlib.sha256(f"{salt}:{uid}:{pid}".encode()).hexdigest()[:10]
        ids[uid] = pid
        taken.add(pid)
        changed = True
    if changed:
        layout.closed.mkdir(parents=True, exist_ok=True)
        layout.closed.chmod(0o700)
        write_json(layout.public_ids_path, doc)
        layout.public_ids_path.chmod(0o600)
    return {uid: ids[uid] for uid in test_unit_ids}


def rekey_split_yaml(layout: Layout, split_yaml: Path | None = None) -> dict:
    """Переименовать ключи test-единиц в уже записанном публичном `split_B.yaml` (без пересчёта манифеста).

    Манифест и его sha256 не меняются: файл `split_B.yaml` пересобирается с теми же значениями, кроме ключей
    `units` у записей `part: test`. Идемпотентно: ключи вида `t-xxxxxxxx` не трогаются.
    """
    split_yaml = split_yaml or SPLIT_B_YAML
    doc = yaml.safe_load(split_yaml.read_text(encoding="utf-8"))
    test_ids = [k for k, v in doc["units"].items() if v["part"] == "test" and not k.startswith("t-")]
    mapping = ensure_public_ids(layout, test_ids)
    doc["units"] = {mapping.get(k, k): v for k, v in sorted(doc["units"].items(), key=lambda kv: (
        mapping.get(kv[0], kv[0])))}
    split_yaml.write_text(yaml.dump(doc, allow_unicode=True, sort_keys=False, width=100), encoding="utf-8")
    return {"renamed": len(test_ids)}


def public_unit(u: dict, a: Assignment) -> dict:
    """Запись единицы в публичный split_B.yaml; у test только имя, набор и размерная полоса (как в A)."""
    part = a.part_of(u["graph"])
    if part == "test":
        return {"part": part, "graph": u["graph"], "set": u["set"], "band": u["band"]}
    return {"part": part, "graph": u["graph"], "set": u["set"], "n_tasks": u["n_tasks"],
            "cycle_time": u["cycle_time"], "m_star": u["m_star"], "hard_for_heuristic": u["hard"],
            "order_strength": u["order_strength"], "band": u["band"]}


def finalize(layout: Layout, units: list[dict], a: Assignment, *, split_yaml: Path | None = None) -> str:
    split_yaml = split_yaml or SPLIT_B_YAML
    manifest = build_manifest(layout, units, a)
    write_json(layout.manifest_path, manifest)
    layout.manifest_path.chmod(0o600)
    digest = sha256_file(layout.manifest_path)
    pids = ensure_public_ids(layout, [u["unit_id"] for u in units if a.part_of(u["graph"]) == "test"])
    public_copies: dict[str, dict] = {}
    test_counts: dict[str, int] = {}
    for sl in iter_slots(layout, units, a):
        if sl["part"] == "test":
            test_counts[sl["parent_instance"]] = test_counts.get(sl["parent_instance"], 0) + 1
            continue
        public_copies.setdefault(sl["part"], {}).setdefault(sl["parent_instance"], []).append(
            {"copy_id": sl["copy_id"], "base_seed": sl["base_seed"], "seed": sl["seed"],
             "seed_id": sl["seed_id"], "attempts": sl["attempts_total"], "filter_level": sl["filter_level"]})
    doc = {
        "version": 1, "date": manifest["date"], "public_split_seed": a.seed, "assignment_draws": a.draws,
        "rules": ("исходные экземпляры: Scholl n 25-89 (14 графов, до 2 тактов на граф) и Otto n = 20 (12 экземпляров); "
                  "только доказанный оптимум, подтверждённый литературой; разбиение по графу: Scholl 3/3/8 графов, "
                  "Otto 3/3/6; все такты графа, оригиналы и копии в одной части"),
        "parts": {p: a.parts[p] for p in PARTS},
        "units": {(pids[u["unit_id"]] if a.part_of(u["graph"]) == "test" else u["unit_id"]): public_unit(u, a)
                  for u in sorted(units, key=lambda x: (pids.get(x["unit_id"], x["unit_id"])))},
        "copies_per_unit": COPIES_PER_UNIT, "perturb_version": PerturbParams().version,
        "copies_public": public_copies,
        "test_copies": {"per_unit": COPIES_PER_UNIT["test"], "total": sum(test_counts.values()),
                        "note": "seed-ы, каноны и эталоны test-копий только в закрытой папке B"},
        "manifest_sha256": digest,
    }
    split_yaml.parent.mkdir(parents=True, exist_ok=True)
    split_yaml.write_text(yaml.dump(doc, allow_unicode=True, sort_keys=False, width=100), encoding="utf-8")
    return digest
