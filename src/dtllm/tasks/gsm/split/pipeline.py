"""Генерация копий с фильтром, эталоны копий, сводки, манифест, публичный файл разбиения.

Этапы (каждый возобновляемый, готовые файлы пропускаются):
1. `run_copies`: для каждой ячейки (часть, цепь, номер копии) до `max_attempts` попыток seed-ов;
   попытка: возмущение, точный MILP в moncayo (лимит времени, старт: лучшее из общего старта и
   решения оригинала, если оно допустимо в копии), фильтр. Принятая копия пишется на диск вместе с
   эталоном moncayo (он же результат фильтра) и журналом попыток.
2. `run_references`: точный MILP в corrected (старт: лучшее решение moncayo копии).
3. `build_summaries`: `perturbed_summary.csv` (без test) и `closed/test_summary.csv`.
4. `finalize`: `manifest.json` (закрытая папка), его sha256 и публичный `experiments/gsm/split_A.yaml`.

Волна v2 (каркас A-v2, `Layout.for_wave("v2")`): те же шаги только для части test, закрытое содержимое в
`<closed>/v2/` (`seeds.json`, `canon/`, `slots/`, `reference/`, `manifest.json`, `test_summary.csv`), публичный
файл `experiments/gsm/split_A_v2.yaml`. Файлы A-v1 не читаются и не пишутся, кроме проверки непересечения: id
копий и приватные seed-ы волны v2 не должны совпадать с A-v1 (`v1_exclusions`).

Модуль недоступен агенту: он читает закрытую папку и приватные seed-ы.
"""

from __future__ import annotations

import csv
import datetime
import json
import secrets
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import highspy
import yaml

from dtllm.tasks.gsm.baselines import common_start
from dtllm.tasks.gsm.canon.convert import dump_chain
from dtllm.tasks.gsm.canon.load import chain_from_data, load_chain_file, validate_data
from dtllm.tasks.gsm.exact.milp import solve
from dtllm.tasks.gsm.model.evaluate import evaluate
from dtllm.tasks.gsm.paths import REPO_ROOT
from dtllm.tasks.gsm.perturb import (
    FilterParams, PerturbParams, check_copy, derive_seed, map_solution, perturb_chain_full,
)
from dtllm.tasks.gsm.split.assign import (
    COPIES_PER_CHAIN, CONTROL, PARTS, SPLIT_SEED, Assignment, assign, size_band,
)
from dtllm.tasks.gsm.split.layout import (
    Layout, WAVE_V1, load_original_dict, load_originals_summary, sha256_file, slot_key, write_json,
)

SPLIT_YAML = REPO_ROOT / "experiments" / "gsm" / "split_A.yaml"
SPLIT_YAML_V2 = REPO_ROOT / "experiments" / "gsm" / "split_A_v2.yaml"
H2_THRESHOLD = 0.005
TIME_LIMIT = 300.0
MAX_ATTEMPTS = 6
MANIFEST_VERSION = 1


def make_assignment(layout: Layout | None = None) -> Assignment:
    n, h2 = load_originals_summary(layout)
    return assign(n, h2, SPLIT_SEED)


def wave_parts(layout: Layout) -> tuple[str, ...]:
    """Части, с которыми работает размещение: все в волне v1, только test в остальных волнах."""
    return PARTS if layout.wave == WAVE_V1 else ("test",)


def v1_manifest_path(layout: Layout) -> Path:
    """Манифест A-v1 (закрытая папка на уровень выше папки волны); только для проверок непересечения."""
    return layout.closed.parent / "manifest.json"


def v1_exclusions(layout: Layout) -> tuple[set[str], set[int]]:
    """id копий и приватные базовые seed-ы A-v1, которые волна не должна повторять (читается в память)."""
    if layout.wave == WAVE_V1:
        return set(), set()
    ids: set[str] = set()
    mp = v1_manifest_path(layout)
    if mp.exists():
        ids = set(json.loads(mp.read_text())["copies"])
    seeds: set[int] = set()
    sp = layout.closed.parent / "seeds.json"
    if sp.exists():
        seeds = {int(v) for v in json.loads(sp.read_text()).values()}
    return ids, seeds


def check_assignment_v1(layout: Layout, a: Assignment) -> None:
    """Разбиение оригиналов в волне v2 не меняется: части совпадают с манифестом A-v1 (если он есть)."""
    mp = v1_manifest_path(layout)
    if layout.wave == WAVE_V1 or not mp.exists():
        return
    v1 = json.loads(mp.read_text())["parts"]
    if {p: list(v1[p]) for p in PARTS} != {p: list(a.parts[p]) for p in PARTS}:
        raise RuntimeError("разбиение оригиналов не совпадает с манифестом A-v1")


def list_slots(a: Assignment) -> list[dict]:
    slots = []
    for part in PARTS:
        for parent in a.parts[part]:
            for k in range(COPIES_PER_CHAIN[part]):
                slots.append({"part": part, "parent": parent, "k": k, "key": slot_key(part, parent, k)})
    return slots


def public_base_seed(part: str, parent: str, k: int) -> int:
    import hashlib
    return int(hashlib.sha256(f"{SPLIT_SEED}:{part}:{parent}:{k}".encode()).hexdigest()[:16], 16)


def load_private_seeds(layout: Layout, slots: list[dict]) -> dict[str, int]:
    """Приватные базовые seed-ы test: создаются один раз (secrets.randbits(64)) и сохраняются.
    В волне v2 они не совпадают с seed-ами A-v1 (и друг с другом); папка волны получает права 0700."""
    layout.closed.mkdir(parents=True, exist_ok=True)
    if layout.wave != WAVE_V1:
        layout.closed.chmod(0o700)
    seeds = json.loads(layout.seeds_path.read_text()) if layout.seeds_path.exists() else {}
    _, taken = v1_exclusions(layout)
    taken = taken | {int(v) for v in seeds.values()}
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
        layout.seeds_path.chmod(0o600)
    return seeds


def _best_warm_start(chain, original_solution, rename):
    """Лучшее из общего старта и решения оригинала (если допустимо в копии), оба в moncayo."""
    cands = []
    try:
        cands.append(common_start(chain, "moncayo"))
    except ValueError:
        pass
    mapped = map_solution(original_solution, rename)
    cands.append(mapped)
    best, best_cost = None, None
    for c in cands:
        r = evaluate(chain, c, "moncayo")
        if r.feasible and r.cost is not None and (best_cost is None or r.cost < best_cost):
            best, best_cost = c, r.cost
    return best


def run_slot(job: dict) -> dict:
    """Рабочая функция процесса: все попытки одной ячейки; пишет файлы, возвращает краткий итог."""
    layout = Layout(Path(job["derived"]), Path(job["closed"]), job.get("wave", WAVE_V1))
    forbidden = set(job.get("forbidden_ids", ()))
    part, parent, k = job["part"], job["parent"], job["k"]
    params = PerturbParams(**{**asdict(PerturbParams()), **job.get("params", {})})
    fparams = FilterParams()
    level = "feasible_only" if parent in CONTROL else "full"
    orig_data = load_original_dict(parent)
    orig_chain = chain_from_data(orig_data)
    ref = json.loads((layout.originals_ref / "exact" / "moncayo" / f"chain_{parent}.json").read_text())
    orig_solution = {"S": ref["S"], "SI": ref["SI"]}

    attempts, kept = [], []
    accepted = None
    t0 = time.time()
    for j in range(job["max_attempts"]):
        seed = derive_seed(job["base_seed"], j)
        data, rename = perturb_chain_full(orig_data, seed, params)
        validate_data(data, check_counts=False)
        if data["chain_id"] in forbidden:  # id копии A-v1: попытка не используется
            continue
        chain = chain_from_data(data)
        ws = _best_warm_start(chain, orig_solution, rename)
        res = solve(chain, "moncayo", time_limit=job["time_limit"], warm_start=ws)
        best = {"S": res.S, "SI": res.SI} if res.S is not None else None
        fr = check_copy(orig_chain, chain, rename, orig_solution, best, res.cost, fparams, level)
        rec = {"attempt": j, "seed_id": data["source"]["perturbation"]["seed_id"], "copy_id": data["chain_id"],
               "status": res.status, "cost": res.cost, "runtime": res.runtime, "filter": fr.to_dict()}
        attempts.append(rec)
        kept.append((seed, data, rename, res, fr))
        if fr.passed:
            accepted = len(kept) - 1  # индекс в attempts/kept (совпадает с j, если попытки не пропускались)
            break
    filter_level = level
    if accepted is None:  # фильтр не пройден: берём первую попытку с допустимым решением (в), помечаем
        feasible = [i for i, x in enumerate(kept) if x[4].feasible]
        if not feasible:
            return {"key": job["key"], "ok": False, "error": "ни в одной попытке нет допустимого решения"}
        accepted = feasible[0]
        filter_level = "relaxed"
    seed, data, rename, res, fr = kept[accepted]
    copy_id = data["chain_id"]
    canon_path = layout.canon_path(part, copy_id)
    canon_path.parent.mkdir(parents=True, exist_ok=True)
    canon_path.write_text(dump_chain(data), encoding="utf-8", newline="\n")
    load_chain_file(canon_path)  # проверка записанного файла схемой и загрузчиком
    d = res.to_dict()
    d.update({"copy_id": copy_id, "parent_chain": parent, "part": part, "n_stages": len(data["stages"]),
              "time_limit": job["time_limit"], "snapshot_date": datetime.date.today().isoformat(),
              "solver": "HiGHS"})
    write_json(layout.ref_path(part, "moncayo", copy_id), d)
    slot = {"key": job["key"], "part": part, "parent_chain": parent, "k": k, "copy_id": copy_id,
            "base_seed": job["base_seed"], "seed": seed, "seed_id": data["source"]["perturbation"]["seed_id"],
            "attempts_total": len(attempts), "accepted_attempt": accepted, "filter_level": filter_level,
            "filter_passed": fr.passed and filter_level != "relaxed", "rename": rename, "attempts": attempts,
            "perturb_params": params.to_dict(), "seconds": round(time.time() - t0, 1)}
    write_json(layout.slot_path(part, job["key"]), slot)
    return {"key": job["key"], "ok": True, "part": part, "attempts": len(attempts), "filter_level": filter_level}


def _note(part: str, msg: str) -> None:
    """Печать без номеров цепей для test (по правилу: про test только агрегаты)."""
    print(msg if part != "test" else "[test] " + msg.split(" ", 1)[0] + " ...", flush=True)


def run_copies(layout: Layout, a: Assignment, *, workers: int = 6, time_limit: float = TIME_LIMIT,
               max_attempts: int = MAX_ATTEMPTS, parts: tuple[str, ...] = PARTS,
               chains: tuple[str, ...] | None = None) -> int:
    parts = tuple(p for p in parts if p in wave_parts(layout))
    slots = [s for s in list_slots(a) if s["part"] in parts and (not chains or s["parent"] in chains)]
    check_assignment_v1(layout, a)
    forbidden_ids, _ = v1_exclusions(layout)
    private = load_private_seeds(layout, slots) if "test" in parts else {}
    n_stages, _ = load_originals_summary(layout)
    jobs = []
    for s in slots:
        if layout.slot_path(s["part"], s["key"]).exists():
            continue
        base = private[s["key"]] if s["part"] == "test" else public_base_seed(s["part"], s["parent"], s["k"])
        jobs.append({**s, "base_seed": base, "derived": str(layout.derived), "closed": str(layout.closed),
                     "time_limit": time_limit, "max_attempts": max_attempts,
                     "wave": layout.wave, "forbidden_ids": sorted(forbidden_ids)})
    jobs.sort(key=lambda j: -n_stages[j["parent"]])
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
                elif j["part"] == "test":
                    print(f"[{time.time() - t0:6.0f}s] test: ячейка готова", flush=True)
                else:
                    print(f"[{time.time() - t0:6.0f}s] {r['key']} попыток={r['attempts']} "
                          f"фильтр={r['filter_level']}", flush=True)
            except Exception:
                failed += 1
                print(f"ОШИБКА {j['part']}:\n{traceback.format_exc() if j['part'] != 'test' else 'см. код'}",
                      flush=True)
    print(f"копии готовы за {time.time() - t0:.0f} с, ошибок: {failed}", flush=True)
    return failed


def _ref_job(job: dict) -> dict:
    layout = Layout(Path(job["derived"]), Path(job["closed"]), job.get("wave", WAVE_V1))
    part, cid = job["part"], job["copy_id"]
    chain = load_chain_file(layout.canon_path(part, cid))
    m = json.loads(layout.ref_path(part, "moncayo", cid).read_text())
    ws = {"S": m["S"], "SI": m["SI"]}
    res = solve(chain, "corrected", time_limit=job["time_limit"], warm_start=ws)
    d = res.to_dict()
    d.update({"copy_id": cid, "parent_chain": job["parent"], "part": part, "n_stages": len(chain.stages),
              "time_limit": job["time_limit"], "snapshot_date": datetime.date.today().isoformat(),
              "solver": "HiGHS"})
    write_json(layout.ref_path(part, "corrected", cid), d)
    return {"part": part, "status": res.status}


def iter_slots(layout: Layout, a: Assignment):
    allowed = wave_parts(layout)
    for s in list_slots(a):
        if s["part"] not in allowed:
            continue
        p = layout.slot_path(s["part"], s["key"])
        if p.exists():
            yield json.loads(p.read_text())


def run_references(layout: Layout, a: Assignment, *, workers: int = 6, time_limit: float = TIME_LIMIT,
                   parts: tuple[str, ...] = PARTS, chains: tuple[str, ...] | None = None) -> int:
    parts = tuple(p for p in parts if p in wave_parts(layout))
    jobs = []
    for sl in iter_slots(layout, a):
        if chains and sl["parent_chain"] not in chains:
            continue
        if sl["part"] not in parts or layout.ref_path(sl["part"], "corrected", sl["copy_id"]).exists():
            continue
        jobs.append({"part": sl["part"], "copy_id": sl["copy_id"], "parent": sl["parent_chain"],
                     "derived": str(layout.derived), "closed": str(layout.closed), "time_limit": time_limit,
                     "wave": layout.wave,
                     "n": json.loads(layout.ref_path(sl["part"], "moncayo", sl["copy_id"]).read_text())["n_stages"]})
    jobs.sort(key=lambda j: -j["n"])
    print(f"эталонов corrected к расчёту: {len(jobs)}, workers={workers}", flush=True)
    failed, t0 = 0, time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_ref_job, j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
                tag = r["status"] if j["part"] != "test" else "готово"
                print(f"[{time.time() - t0:6.0f}s] {j['part']} corrected {tag}", flush=True)
            except Exception:
                failed += 1
                print(f"ОШИБКА {j['part']}:\n{traceback.format_exc() if j['part'] != 'test' else 'см. код'}",
                      flush=True)
    print(f"эталоны corrected готовы за {time.time() - t0:.0f} с, ошибок: {failed}", flush=True)
    return failed


SUMMARY_COLS = ["copy_id", "part", "parent_chain", "n_stages", "attempts", "filter_level", "filter_passed",
                "status_moncayo", "cost_moncayo", "bound_moncayo", "gap_moncayo",
                "status_corrected", "cost_corrected", "bound_corrected", "gap_corrected",
                "level_cost_moncayo", "level_cost_corrected", "improvement_corrected", "h2_selected",
                "trivial_excess_moncayo"]


def summary_rows(layout: Layout, a: Assignment, parts: tuple[str, ...]) -> list[dict]:
    rows = []
    for sl in iter_slots(layout, a):
        part, cid = sl["part"], sl["copy_id"]
        if part not in parts:
            continue
        chain = load_chain_file(layout.canon_path(part, cid))
        mon = json.loads(layout.ref_path(part, "moncayo", cid).read_text())
        cp = layout.ref_path(part, "corrected", cid)
        cor = json.loads(cp.read_text()) if cp.exists() else None
        r = {"copy_id": cid, "part": part, "parent_chain": sl["parent_chain"], "n_stages": len(chain.stages),
             "attempts": sl["attempts_total"], "filter_level": sl["filter_level"],
             "filter_passed": sl["filter_passed"],
             "status_moncayo": mon["status"], "cost_moncayo": mon["cost"], "bound_moncayo": mon["best_bound"],
             "gap_moncayo": mon["gap"], "level_cost_moncayo": mon["cost"]}
        r["status_corrected"] = cor["status"] if cor else "MISSING"
        r["cost_corrected"] = cor["cost"] if cor else None
        r["bound_corrected"] = cor["best_bound"] if cor else None
        r["gap_corrected"] = cor["gap"] if cor else None
        lvl = evaluate(chain, {"S": mon["S"], "SI": mon["SI"]}, "corrected")
        r["level_cost_corrected"] = lvl.cost if lvl.feasible else None
        imp = None
        if cor and cor["cost"] is not None and r["level_cost_corrected"]:
            imp = max(0.0, (r["level_cost_corrected"] - cor["cost"]) / r["level_cost_corrected"])
        r["improvement_corrected"] = imp
        r["h2_selected"] = bool(imp is not None and imp > H2_THRESHOLD)
        att = sl["attempts"][sl["accepted_attempt"]]["filter"]
        r["trivial_excess_moncayo"] = att["b_trivial_excess"]
        rows.append(r)
    rows.sort(key=lambda r: (r["part"], r["parent_chain"], r["copy_id"]))
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLS)
        w.writeheader()
        w.writerows(rows)


def aggregate(rows: list[dict]) -> dict:
    return {"copies": len(rows),
            "optimal_moncayo": sum(r["status_moncayo"] == "OPTIMAL" for r in rows),
            "optimal_corrected": sum(r["status_corrected"] == "OPTIMAL" for r in rows),
            "h2_selected": sum(r["h2_selected"] for r in rows),
            "filter_full_passed": sum(r["filter_passed"] for r in rows),
            "filter_relaxed": sum(r["filter_level"] == "relaxed" for r in rows),
            "attempts_total": sum(r["attempts"] for r in rows)}


def build_summaries(layout: Layout, a: Assignment) -> dict:
    if layout.wave != WAVE_V1:  # волна v2: только test, публичную сводку A-v1 не трогаем
        tst = summary_rows(layout, a, ("test",))
        _write_csv(layout.closed / "test_summary.csv", tst)
        return {"test": aggregate(tst)}
    pub = summary_rows(layout, a, ("tune", "validation", "control"))
    _write_csv(layout.originals_ref / "perturbed_summary.csv", pub)
    tst = summary_rows(layout, a, ("test",))
    _write_csv(layout.closed / "test_summary.csv", tst)
    out = {p: aggregate([r for r in pub if r["part"] == p]) for p in ("tune", "validation", "control")}
    out["test"] = aggregate(tst)
    return out


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def build_manifest(layout: Layout, a: Assignment) -> dict:
    from dtllm.tasks.gsm.paths import CANON_A_DIR
    allowed = wave_parts(layout)
    originals = {c: sha256_file(CANON_A_DIR / f"chain_{c}.yaml") for p in allowed for c in a.parts[p]}
    copies = {}
    for sl in iter_slots(layout, a):
        copies[sl["copy_id"]] = {"part": sl["part"], "parent_chain": sl["parent_chain"], "k": sl["k"],
                                 "sha256": sha256_file(layout.canon_path(sl["part"], sl["copy_id"]))}
    extra = {}
    if layout.wave != WAVE_V1:
        mp = v1_manifest_path(layout)
        extra = {"wave": layout.wave, "v1_manifest_sha256": sha256_file(mp) if mp.exists() else None}
    return {
        **extra,
        "version": MANIFEST_VERSION,
        "date": datetime.date.today().isoformat(),
        "public_split_seed": a.seed, "assignment_draw": a.draw, "parts": a.parts,
        "perturb_params": PerturbParams().to_dict(), "filter_params": asdict(FilterParams()),
        "time_limit": TIME_LIMIT, "max_attempts": MAX_ATTEMPTS,
        "code": {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
                 "dtllm": "0.1.0", "highspy": highspy.Highs().version(), "python": sys.version.split()[0]},
        "originals_sha256": dict(sorted(originals.items())),
        "copies": dict(sorted(copies.items())),
    }


class _QuotedDigitsDumper(yaml.SafeDumper):
    """Номера цепей ('08') всегда в кавычках: без них часть загрузчиков YAML прочтёт число."""


_QuotedDigitsDumper.add_representer(
    str, lambda d, v: d.represent_scalar("tag:yaml.org,2002:str", v, style="'" if v.isdigit() else None))


def finalize(layout: Layout, a: Assignment, *, split_yaml: Path | None = None) -> str:
    split_yaml = split_yaml or (SPLIT_YAML if layout.wave == WAVE_V1 else SPLIT_YAML_V2)
    if layout.wave != WAVE_V1 and split_yaml.resolve() == SPLIT_YAML.resolve():
        raise ValueError("волна v2 не пишет в split_A.yaml (файл A-v1)")
    manifest = build_manifest(layout, a)
    mpath = layout.closed / "manifest.json"
    write_json(mpath, manifest)
    digest = sha256_file(mpath)
    n, h2 = load_originals_summary(layout)
    public_copies: dict[str, dict] = {}
    test_counts: dict[str, int] = {}
    for sl in iter_slots(layout, a):
        if sl["part"] == "test":
            test_counts[sl["parent_chain"]] = test_counts.get(sl["parent_chain"], 0) + 1
            continue
        public_copies.setdefault(sl["part"], {}).setdefault(sl["parent_chain"], []).append(
            {"copy_id": sl["copy_id"], "base_seed": sl["base_seed"], "seed": sl["seed"],
             "seed_id": sl["seed_id"], "attempts": sl["attempts_total"], "filter_level": sl["filter_level"]})
    doc = {
        "version": 1,
        "date": manifest["date"],
        "public_split_seed": a.seed,
        "assignment_draw": a.draw,
        "rules": ("01-04 в tune; 13 и 31 в control; остальные 32: tune +4, validation 8, test 20; "
                  "страты: полоса размера x h2_selected; в test не меньше 8 цепей h2_selected"),
        "size_bands": ["<=60", "61-200", "201-700", ">700"],
        "parts": {p: a.parts[p] for p in PARTS},
        "chain_info": {c: {"n_stages": n[c], "band": size_band(n[c]), "h2_selected": h2[c]} for c in sorted(n)},
        "copies_per_chain": COPIES_PER_CHAIN,
        "perturb_version": PerturbParams().version,
        "copies_public": public_copies,
        "test_copies": {"per_chain": COPIES_PER_CHAIN["test"], "total": sum(test_counts.values()),
                        "note": "seed-ы, каноны и эталоны test копий только в закрытой папке"},
        "manifest_sha256": digest,
    }
    if layout.wave != WAVE_V1:
        doc["wave"] = layout.wave
        doc["rules"] = ("волна A-v2: те же 20 test-цепей и то же разбиение, что в A-v1; свежие копии с новыми "
                        "приватными seed-ами; фильтр копий и эталоны как в A-v1")
        doc["test_copies"]["note"] = "seed-ы, каноны и эталоны копий только в закрытой папке волны v2"
    split_yaml.parent.mkdir(parents=True, exist_ok=True)
    split_yaml.write_text(yaml.dump(doc, Dumper=_QuotedDigitsDumper, allow_unicode=True, sort_keys=False, width=100), encoding="utf-8")
    return digest
