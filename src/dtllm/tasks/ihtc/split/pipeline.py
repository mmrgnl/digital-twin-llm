"""Построение разбиения C (возобновляемо), манифест, split_C.yaml и независимая проверка по файлам.

Каждая ячейка части идёт по своей последовательности seed-ов, пока не наберёт квоту; результат
каждой попытки (принята или причина отказа) пишется в файл кандидата. Для test seed-ы берутся из
secrets, всё лежит в закрытой папке, в вывод идут только агрегаты.
"""

import datetime
import json
import secrets
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import ortools
import yaml

from ..canon.convert import dump_canon, from_canon, load_canon, to_canon
from ..model.instance import Instance
from ..model.nursing import evaluate_plan
from ..model.solution import Solution
from ..model.start import start_plan
from ..paths import SPLIT_C_V2_YAML, SPLIT_C_YAML
from ..validator.run import run_validator
from . import select
from .layout import (CELLS, OPEN_PARTS, OPEN_SEED_BASE, PARTS, WAVE_PARTS, WAVE_QUOTAS, Layout, cell_name, cell_quota,
                     data_sha256, sha256_file, write_json, write_text)

MAX_CANDIDATES = 99  # на ячейку части
MANIFEST_VERSION = 1


def _private(path: Path) -> None:
    path.chmod(0o600)


def ensure_closed(layout: Layout) -> str:
    """Закрытая папка (права 0700) и приватная соль нейтральных id."""
    layout.closed.mkdir(parents=True, exist_ok=True)
    layout.closed.chmod(0o700)
    if not layout.salt_path.exists():
        write_json(layout.salt_path, {"salt": secrets.token_hex(16)})
        _private(layout.salt_path)
    return json.loads(layout.salt_path.read_text())["salt"]


def unit_id_for(part: str, cell: int, seed: int, salt: str, digest: str) -> str:
    if part == "test":
        import hashlib
        return "t-" + hashlib.sha256(f"{salt}:{digest}".encode()).hexdigest()[:10]
    return f"{part}-{cell_name(cell)}-{seed}"


def _candidate(layout: Layout, part: str, cell: int, k: int, taken: set[str], salt: str,
               options: dict) -> dict:
    path = layout.candidate_path(part, cell, k)
    record = json.loads(path.read_text()) if path.exists() else None
    if record and "reason" in record:
        return record
    if record is None:  # seed test записывается до расчёта, чтобы повторный запуск взял тот же
        seed = secrets.randbits(63) if part == "test" else OPEN_SEED_BASE[part] + 100 * cell + k
        record = {"part": part, "cell": cell, "k": k, "seed": seed}
        write_json(path, record)
        if part == "test":
            _private(path)
    seed = record["seed"]
    try:
        data = select.generate_data(seed, CELLS[cell])
    except ValueError:
        record["reason"] = "generator"
    else:
        digest = data_sha256(data)
        unit_id = unit_id_for(part, cell, seed, salt, digest)
        if digest in taken:
            record["reason"] = "duplicate"
        else:
            canon = to_canon(data, unit_id)
            result = select.screen(canon, **options)
            record["reason"] = result["reason"]
            record["data_sha256"] = digest
            if result["reason"] is None:
                canon_path = layout.canon_path(part, unit_id)
                write_text(canon_path, dump_canon(canon))
                ref = {**result["reference"], "unit_id": unit_id, "part": part, "seed": seed,
                       "cell": dict(zip(("patients", "days", "rooms"), CELLS[cell])),
                       "canon_sha256": sha256_file(canon_path)}
                write_json(layout.ref_path(part, unit_id), ref)
                if part == "test":
                    _private(canon_path)
                    _private(layout.ref_path(part, unit_id))
                record["unit_id"] = unit_id
    write_json(path, record)
    if part == "test":
        _private(path)
    return record


def fill_cell(job: dict) -> list[dict]:
    """Все попытки одной ячейки до квоты (рабочий процесс)."""
    layout = Layout(*map(Path, job["layout"]))
    part, cell, taken = job["part"], job["cell"], set(job["taken"])
    records, accepted = [], 0
    for k in range(MAX_CANDIDATES):
        if accepted == job["quota"]:
            return records
        record = _candidate(layout, part, cell, k, taken, job["salt"], job["options"])
        records.append(record)
        if record["reason"] is None:
            accepted += 1
            taken.add(record["data_sha256"])
    raise RuntimeError(f"{part}: квота ячейки не набрана за {MAX_CANDIDATES} попыток")


def candidates(layout: Layout, part: str) -> list[dict]:
    base = layout.candidate_path(part, 0, 0).parent
    return [json.loads(p.read_text()) for p in sorted(base.glob(f"{part}_*.json"))]


def accepted_refs(layout: Layout, part: str) -> list[dict]:
    refs = [json.loads(layout.ref_path(part, r["unit_id"]).read_text())
            for r in candidates(layout, part) if r.get("reason", 0) is None]
    return sorted(refs, key=lambda r: r["unit_id"])


def aggregates(layout: Layout, part: str) -> dict:
    """Только агрегаты (годятся и для test)."""
    records = [r for r in candidates(layout, part) if "reason" in r]
    refs = accepted_refs(layout, part)
    rejected = Counter(r["reason"] for r in records if r["reason"] is not None)
    out = {"units": len(refs), "candidates": len(records),
           "rejected": {reason: rejected[reason] for reason in select.REASONS if rejected[reason]}}
    if refs:
        out["hard_share"] = round(sum(r["hard"] for r in refs) / len(refs), 3)
        for key in ("patients", "days", "rooms"):
            out[f"mean_{key}"] = round(sum(r["cell"][key] for r in refs) / len(refs), 2)
    return out


def previous_hashes(layout: Layout) -> set[str]:
    """Для волны v2: хэши данных всех прежних задач (tune, validation и test волны v1)."""
    base = layout.base()
    if not base.manifest_path.exists():
        raise RuntimeError("нет манифеста test волны v1: дубликаты с ним проверить нельзя")
    hashes = {u["data_sha256"] for u in json.loads(base.manifest_path.read_text())["units"].values()}
    for part in OPEN_PARTS:
        refs = accepted_refs(base, part)
        if not refs:
            raise RuntimeError(f"нет построенной части {part}: дубликаты с ней проверить нельзя")
        hashes |= {r["data_sha256"] for r in refs}
    return hashes


def build(layout: Layout, parts: tuple[str, ...], *, parallel: int = 2, quotas: dict[str, int] | None = None,
          options: dict | None = None) -> None:
    quotas = quotas or WAVE_QUOTAS[layout.wave]
    if set(parts) - set(WAVE_PARTS[layout.wave]):
        raise RuntimeError(f"в волне {layout.wave} только части {WAVE_PARTS[layout.wave]}")
    if "test" in parts and layout.manifest_path.exists():
        raise RuntimeError("манифест test уже записан: test строится один раз")
    for part in parts:
        salt = ensure_closed(layout) if part == "test" else ""
        if layout.wave == "v1":
            taken = {r["data_sha256"] for other in PARTS[:PARTS.index(part)] for r in accepted_refs(layout, other)}
        else:
            taken = previous_hashes(layout)
        jobs = [{"layout": [str(layout.public_canon), str(layout.public_ref), str(layout.closed)], "part": part,
                 "cell": cell, "quota": cell_quota(part, cell, quotas), "taken": sorted(taken), "salt": salt,
                 "options": options or {}} for cell in range(len(CELLS)) if cell_quota(part, cell, quotas)]
        jobs.sort(key=lambda j: -(CELLS[j["cell"]][0] * CELLS[j["cell"]][2]))
        started, done = time.time(), 0
        if parallel <= 1:
            for job in jobs:
                fill_cell(job)
        else:
            with ProcessPoolExecutor(max_workers=parallel) as pool:
                futures = [pool.submit(fill_cell, job) for job in jobs]
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as error:
                        if part == "test":  # без значений и seed-ов
                            raise RuntimeError(f"test: ошибка ячейки ({type(error).__name__})") from None
                        raise
                    done += 1
                    print(f"[{time.time() - started:5.0f}s] {part}: ячеек готово {done} из {len(jobs)}", flush=True)
        print(f"{part}: {json.dumps(aggregates(layout, part), ensure_ascii=False)}", flush=True)


def default_split_yaml(layout: Layout) -> Path:
    return SPLIT_C_YAML if layout.wave == "v1" else SPLIT_C_V2_YAML


def finalize(layout: Layout, *, split_yaml: Path | None = None, quotas: dict[str, int] | None = None) -> str:
    """Манифест test (закрытая папка) и публичный split_C.yaml (split_C_v2.yaml: только агрегаты)."""
    split_yaml = split_yaml or default_split_yaml(layout)
    quotas = quotas or WAVE_QUOTAS[layout.wave]
    parts = WAVE_PARTS[layout.wave]
    ensure_closed(layout)
    refs = {part: accepted_refs(layout, part) for part in parts}
    for part in parts:
        if len(refs[part]) != quotas[part]:
            raise RuntimeError(f"{part}: единиц {len(refs[part])}, нужно {quotas[part]}")
    hashes = [r["data_sha256"] for part in parts for r in refs[part]]
    if len(set(hashes)) != len(hashes) or (layout.wave != "v1" and set(hashes) & previous_hashes(layout)):
        raise RuntimeError("данные единиц повторяются")
    if not layout.manifest_path.exists():
        units = {r["unit_id"]: {"canon_sha256": sha256_file(layout.canon_path("test", r["unit_id"])),
                                "reference_sha256": sha256_file(layout.ref_path("test", r["unit_id"])),
                                "data_sha256": r["data_sha256"], "hard": r["hard"]} for r in refs["test"]}
        write_json(layout.manifest_path, {
            "version": MANIFEST_VERSION, "date": datetime.date.today().isoformat(), "units": units,
            "ortools": ortools.__version__, "aggregates": aggregates(layout, "test")})
        _private(layout.manifest_path)
    digest = sha256_file(layout.manifest_path)
    if layout.wave != "v1":
        agg = aggregates(layout, "test")
        doc = {
            "version": 1, "wave": layout.wave, "date": json.loads(layout.manifest_path.read_text())["date"],
            "family": "C", "rules": "те же, что у разбиения C (docs/family_C_split.md, раздел о волне v2)",
            "parts": {"test": {"units": len(refs["test"]), "hard": sum(r["hard"] for r in refs["test"])}},
            "rejected": agg["rejected"], "manifest_sha256": digest,
        }
        write_text(split_yaml, yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, width=110))
        return digest
    doc = {
        "version": 1, "date": json.loads(layout.manifest_path.read_text())["date"], "family": "C",
        "rules": ("docs/family_C_split.md: пациентов 10/12/14, дней 7/14, палат 2/3; доказанный полный оптимум "
                  "(120 с, 4 потока, валидатор), доказанная расстановка медсестёр, разрыв старта больше 5%"),
        "parts": {part: {"units": len(refs[part])} for part in PARTS},
        "rejected_open": {part: aggregates(layout, part)["rejected"] for part in OPEN_PARTS},
        "units": {r["unit_id"]: {"part": part, "seed": r["seed"], **r["cell"], "sha256": r["canon_sha256"],
                                 "hard": r["hard"]} for part in OPEN_PARTS for r in refs[part]},
        "manifest_sha256": digest,
    }
    write_text(split_yaml, yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, width=110))
    return digest


def check_unit(job: dict) -> str | None:
    """Повторная проверка одной единицы по файлам; None или название нарушенного правила."""
    layout = Layout(*map(Path, job["layout"]))
    part, uid = job["part"], job["unit_id"]
    ref = json.loads(layout.ref_path(part, uid).read_text())
    path = layout.canon_path(part, uid)
    if sha256_file(path) != ref["canon_sha256"]:
        return "canon_sha256"
    canon = load_canon(path)
    cell = tuple(ref["cell"][k] for k in ("patients", "days", "rooms"))
    if dump_canon(to_canon(select.generate_data(ref["seed"], cell), uid)).encode() != path.read_bytes():
        return "seed_reproduction"
    data = from_canon(canon)
    if data_sha256(data) != ref["data_sha256"]:
        return "data_sha256"
    instance = Instance(data)
    checked = run_validator(data, ref["solution"])
    if (ref["status"], ref["bound"]) != ("OPTIMAL", ref["value"]) or checked["total_violations"] \
            or checked["total_cost"] != ref["value"]:
        return "optimum"
    for name, patients, value in (("optimal_nurses", ref["optimal_patients"], ref["value"]),
                                  ("start_nurses", ref["start_patients"], ref["start_value"])):
        r = evaluate_plan(instance, Solution.from_json(instance, {"patients": patients}).patients)
        if not (r.evaluation.feasible and r.proven and r.evaluation.total_cost == value):
            return name
    if Solution.from_json(instance, {"patients": ref["start_patients"]}).patients != start_plan(instance):
        return "start_plan"
    if (ref["start_value"] - ref["value"]) / ref["value"] <= select.GAP_MIN:
        return "start_gap"
    plans = select.random_feasible_plans(instance, f"proof:{ref['data_sha256']}")
    if len(plans) < select.RANDOM_PLANS or any(select._proven_plan(instance, p) is None for p in plans):
        return "random_nurses"
    best = select.best_random_greedy(instance, f"hard:{ref['data_sha256']}")
    if best != ref["best_random30"] or select.is_hard(best, ref["value"]) != ref["hard"]:
        return "hard"
    return None


def verify(layout: Layout, *, split_yaml: Path | None = None, parts: tuple[str, ...] | None = None,
           parallel: int = 4) -> dict:
    """Независимый проход по файлам. Возвращает только счётчики (для test без id и значений)."""
    split_yaml = split_yaml or default_split_yaml(layout)
    parts = parts or WAVE_PARTS[layout.wave]
    doc = yaml.safe_load(split_yaml.read_text(encoding="utf-8"))
    out: dict = {"manifest_sha256_ok": True, "parts": {}}
    hashes: list[str] = []
    for part in parts:
        if part == "test":
            out["manifest_sha256_ok"] = sha256_file(layout.manifest_path) == doc["manifest_sha256"]
            listed = json.loads(layout.manifest_path.read_text())["units"]
            bad_files = sum(
                sha256_file(layout.canon_path(part, u)) != v["canon_sha256"]
                or sha256_file(layout.ref_path(part, u)) != v["reference_sha256"] for u, v in listed.items())
        else:
            listed = {u: v for u, v in doc["units"].items() if v["part"] == part}
            bad_files = sum(sha256_file(layout.canon_path(part, u)) != v["sha256"] for u, v in listed.items())
        hashes += [json.loads(layout.ref_path(part, u).read_text())["data_sha256"] for u in listed]
        jobs = [{"layout": [str(layout.public_canon), str(layout.public_ref), str(layout.closed)], "part": part,
                 "unit_id": u} for u in sorted(listed)]
        with ProcessPoolExecutor(max_workers=parallel) as pool:
            failed = Counter(r for r in pool.map(check_unit, jobs) if r)
        out["parts"][part] = {"units": len(listed), "bad_files": bad_files, "failed": dict(failed)}
    out["duplicates"] = len(hashes) - len(set(hashes))
    if layout.wave != "v1":
        out["duplicates_with_previous"] = len(set(hashes) & previous_hashes(layout))
        out["duplicates"] += out["duplicates_with_previous"]
    return out
