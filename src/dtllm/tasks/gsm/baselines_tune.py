"""Настройка простых методов на tune, проверка на validation, выбор лучшего простого метода для H3.

    .venv/bin/python -m dtllm.tasks.gsm.baselines_tune [--date ГГГГ-ММ-ДД] [--workers N] [--ks 20 50 200]

Для каждого метода небольшая сетка гиперпараметров (`GRIDS`) прогоняется на единицах tune
(оригиналы и копии) при каждом K; по каждому (метод, K) выбирается конфигурация с лучшим
показателем на tune. Затем выбранные конфигурации прогоняются на validation (другие seed-ы).
Показатель: (A1 + A2) / 2, где A1 и A2 это доли успехов H1 (moncayo) и H2 (corrected, только
h2_selected), усреднённые по кластерам (предрегистрация, H3); при равенстве меньше средний разрыв
в moncayo. `moncayo_polish` получает решение Moncayo, которого нет у агента: считается и
выводится, но «лучший простой метод» для H3 выбирается без него. Test не читается и не
запускается. Результаты: derived/experiments/gsm/baselines_tune/<дата>/ (results.csv, summary.csv,
selected.json, report.md).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import fmean

from dtllm.tasks.gsm.analysis import RunRecord, cluster_scores
from dtllm.tasks.gsm.paths import DERIVED_DIR
from dtllm.tasks.gsm.runs.scoring import score
from dtllm.tasks.gsm.runs.units import UnitRef, list_units, unit_reference
from dtllm.tasks.gsm.search import METHOD_NAMES, PARAMS, PRIVILEGED, STOCHASTIC, run_method

KS = (20, 50, 200)
TUNE_SEEDS = (0, 1, 2)
VALIDATION_SEEDS = (1000, 1001, 1002)
OUT_BASE = DERIVED_DIR / "experiments" / "gsm" / "baselines_tune"


def _grid(**axes) -> list[dict]:
    keys = list(axes)
    return [dict(zip(keys, values, strict=True)) for values in product(*axes.values())]


def _annealing_grid() -> list[dict]:
    return [{"t0": t0, "t_final": t0 / 100, "step_frac": sf} for t0 in (0.001, 0.01) for sf in (0.05, 0.3)]


GRIDS: dict[str, list[dict]] = {
    "single": [{}],
    "block": [{}],
    "random_block": _grid(restart_patience=(20, 50), block_size=(2, 3)),
    "random_search": _grid(patch_size=(1, 3), full_prob=(0.0, 0.2)),
    "coordinate_descent": _grid(n_starts=(1, 3), step_frac=(0.25, 0.05), order=("coef", "random")),
    "simulated_annealing": _annealing_grid(),
    "simple_rules": [{}],
    "moncayo_polish": _grid(step_frac=(0.05, 0.25), order=("coef", "random")),
    "relaxation_round": _grid(n_starts=(3, 8), solver=("auto", "slp")),
}


def config_id(method: str, params: dict) -> str:
    return method + ":" + (",".join(f"{k}={v}" for k, v in sorted(params.items())) or "-")


def _seeds(method: str, seeds: tuple[int, ...]) -> tuple[int, ...]:
    return seeds if method in STOCHASTIC else seeds[:1]


def _job(job: dict) -> list[dict]:
    ref: UnitRef = job["ref"]
    chain = ref.unit.load_chain()
    model = job["eval_model"]
    rows = []
    for method, params in job["configs"]:
        cid = config_id(method, params)
        for seed in _seeds(method, job["seeds"]):
            for k in job["ks"]:
                r = run_method(chain, method, k, model=model, seed=seed, params=params,
                               warm=ref.level_solution if method in PRIVILEGED else None)
                rows.append({
                    "stage": job["stage"], "method": method, "config": cid, "params": json.dumps(params, sort_keys=True),
                    "K": k, "unit": ref.unit.unit_id, "cluster": ref.unit.cluster, "kind": ref.unit.kind,
                    "eval_model": model, "seed": seed, "evaluations": r.evaluations, "seconds": round(r.seconds, 4),
                    "whitebox_seconds": r.notes.get("whitebox_seconds", ""), **score(r.best_cost, ref, model),
                })
    return rows


def run_stage(stage: str, refs: list[UnitRef], configs_by_k: dict[int, list[tuple[str, dict]]],
              seeds: tuple[int, ...], workers: int) -> list[dict]:
    """configs_by_k: K -> [(метод, параметры)]. Группируем по единице и модели оценки (общий кэш релаксации)."""
    jobs = []
    for ref in refs:
        for model in ref.eval_models():
            by_cfg: dict[tuple[str, str], tuple[str, dict, list[int]]] = {}
            for k, cfgs in configs_by_k.items():
                for method, params in cfgs:
                    key = (method, json.dumps(params, sort_keys=True))
                    by_cfg.setdefault(key, (method, params, []))[2].append(k)
            # K внутри одной конфигурации запускаются подряд: кэш релаксации общий
            for method, params, ks in by_cfg.values():
                jobs.append({"stage": stage, "ref": ref, "eval_model": model, "configs": [(method, params)],
                             "seeds": seeds, "ks": sorted(ks)})
    # крупные цепи вперёд, чтобы хвост был короче
    jobs.sort(key=lambda j: -_size(j["ref"]))
    rows: list[dict] = []
    if workers <= 1:
        for job in jobs:
            rows += _job(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(_job, jobs, chunksize=4):
                rows += part
    return rows


def _size(ref: UnitRef) -> int:
    return len(ref.level_solution["S"])


def records_of(rows: list[dict], refs: dict[str, UnitRef]) -> tuple[list[RunRecord], dict]:
    records = []
    for r in rows:
        cost = None if r["cost"] in ("", None) else float(r["cost"])
        records.append(RunRecord(r["cluster"], r["unit"], f"{r['config']}@{r['K']}", int(r["seed"]),
                                 r["eval_model"], cost))
    return records, {u: ref.to_analysis() for u, ref in refs.items()}


def summarize(rows: list[dict], refs: dict[str, UnitRef]) -> list[dict]:
    """Сводка по (стадия, метод, конфигурация, K)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["stage"], r["method"], r["config"], int(r["K"]))].append(r)
    out = []
    for (stage, method, cfg, k), rs in sorted(groups.items()):
        records, analysis_refs = records_of(rs, refs)
        label = f"{cfg}@{k}"
        a1 = cluster_scores(records, analysis_refs, hypothesis="H1", method=label)
        a2 = cluster_scores(records, analysis_refs, hypothesis="H2", method=label)
        a2s = cluster_scores(records, analysis_refs, hypothesis="H2", method=label, share=True)
        m_gaps = _unit_mean([(r["unit"], r["gap"]) for r in rs if r["eval_model"] == "moncayo" and r["gap"] not in ("", None)])
        c_gaps = _unit_mean([(r["unit"], r["gap"]) for r in rs if r["eval_model"] == "corrected" and r["gap"] not in ("", None)])
        a1v = fmean(a1.values()) if a1 else float("nan")
        a2v = fmean(a2.values()) if a2 else float("nan")
        vals = [v for v in (a1v, a2v) if v == v]
        infeasible = sum(1 for r in rs if r["cost"] in ("", None))
        out.append({
            "stage": stage, "method": method, "config": cfg, "K": k, "n_runs": len(rs),
            "A1_h1_share": a1v, "A2_h2_share": a2v, "score": fmean(vals) if vals else float("nan"),
            "H2_improvement_share": fmean(a2s.values()) if a2s else float("nan"),
            "gap_moncayo": fmean(m_gaps) if m_gaps else float("nan"),
            "gap_corrected": fmean(c_gaps) if c_gaps else float("nan"),
            "no_feasible_runs": infeasible, "mean_evaluations": fmean(int(r["evaluations"]) for r in rs),
            "privileged": method in PRIVILEGED,
        })
    return out


def _unit_mean(pairs: list[tuple[str, float]]) -> list[float]:
    per: dict[str, list[float]] = defaultdict(list)
    for u, g in pairs:
        per[u].append(float(g))
    return [fmean(v) for v in per.values()]


def _sort_key(s: dict):
    nan = float("-inf")
    return (-(s["score"] if s["score"] == s["score"] else nan), s["gap_moncayo"] if s["gap_moncayo"] == s["gap_moncayo"] else 9e9)


def select_configs(summary: list[dict]) -> dict[int, dict[str, dict]]:
    """Для каждого (K, метод) конфигурация с лучшим показателем на tune."""
    best: dict[int, dict[str, dict]] = defaultdict(dict)
    for s in sorted((x for x in summary if x["stage"] == "tune"), key=_sort_key):
        best[s["K"]].setdefault(s["method"], s)
    return best


def pick_best_simple(summary: list[dict], ks: tuple[int, ...]) -> dict[int, dict]:
    out = {}
    for k in ks:
        cands = [s for s in summary if s["stage"] == "validation" and s["K"] == k and not s["privileged"]]
        if cands:
            out[k] = sorted(cands, key=lambda s: (_sort_key(s), s["method"]))[0]
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for r in rows:
        for key in r:
            if key not in fields:
                fields.append(key)
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _fmt(v, pct: bool = False) -> str:
    if v is None or v != v:
        return "—"
    return f"{100 * v:.2f}%" if pct else f"{v:.3f}"


def render_report(date: str, summary: list[dict], best_cfg: dict, best_simple: dict, ks: tuple[int, ...],
                  meta: dict) -> str:
    lines = [f"# Настройка простых методов ({date})", "",
             f"Единицы: tune {meta['n_tune']}, validation {meta['n_validation']} (оригиналы и копии). K: {list(ks)}. "
             f"Seed-ы tune {list(TUNE_SEEDS)}, validation {list(VALIDATION_SEEDS)}. Test не использовался.", "",
             "Столбцы: A1 доля успехов H1 (moncayo, по кластерам), A2 доля успехов H2 (corrected, h2_selected), "
             "показатель (A1+A2)/2, доля найденного улучшения H2, средний разрыв до эталона (moncayo: к ref_moncayo; "
             "corrected: к best_corrected, только h2_selected), число запусков без допустимого решения.", ""]
    for stage in ("tune", "validation"):
        lines += [f"## {stage}", ""]
        for k in ks:
            lines += [f"### K = {k}", "",
                      "| метод | конфигурация | A1 | A2 | показатель | улучшение H2 | разрыв moncayo | разрыв corrected | без решения |",
                      "|---|---|---|---|---|---|---|---|---|"]
            rows = [s for s in summary if s["stage"] == stage and s["K"] == k]
            if stage == "tune":
                rows = [best_cfg[k][m] for m in METHOD_NAMES if m in best_cfg.get(k, {})]
            for s in sorted(rows, key=_sort_key):
                lines.append(f"| {s['method']}{' (привилегированный)' if s['privileged'] else ''} | `{s['config'].split(':', 1)[1]}` | "
                             f"{_fmt(s['A1_h1_share'], True)} | {_fmt(s['A2_h2_share'], True)} | {_fmt(s['score'], True)} | "
                             f"{_fmt(s['H2_improvement_share'], True)} | {_fmt(s['gap_moncayo'], True)} | "
                             f"{_fmt(s['gap_corrected'], True)} | {s['no_feasible_runs']} |")
            lines.append("")
    lines += ["## Лучший простой метод на validation (для H3)", "",
              "Выбор среди методов без привилегированной информации; `moncayo_polish` исключён.", "",
              "| K | метод | конфигурация | показатель | A1 | A2 |", "|---|---|---|---|---|---|"]
    for k, s in best_simple.items():
        lines.append(f"| {k} | {s['method']} | `{s['config'].split(':', 1)[1]}` | {_fmt(s['score'], True)} | "
                     f"{_fmt(s['A1_h1_share'], True)} | {_fmt(s['A2_h2_share'], True)} |")
    return "\n".join(lines) + "\n"


def tune(out_dir: Path, *, ks: tuple[int, ...] = KS, methods: tuple[str, ...] = METHOD_NAMES, workers: int = 1,
         limit_clusters: list[str] | None = None, grids: dict[str, list[dict]] | None = None,
         layout=None, tune_seeds: tuple[int, ...] = TUNE_SEEDS,
         validation_seeds: tuple[int, ...] = VALIDATION_SEEDS) -> dict:
    grids = grids or GRIDS
    out_dir.mkdir(parents=True, exist_ok=False)
    refs_by_part = {}
    for part in ("tune", "validation"):
        units = list_units(part, layout, clusters=limit_clusters)
        refs_by_part[part] = [unit_reference(u, layout) for u in units]
    all_refs = {r.unit.unit_id: r for rs in refs_by_part.values() for r in rs}
    print(f"единиц: tune {len(refs_by_part['tune'])}, validation {len(refs_by_part['validation'])}", flush=True)

    tune_cfgs = {k: [(m, p) for m in methods for p in grids[m]] for k in ks}
    rows_tune = run_stage("tune", refs_by_part["tune"], tune_cfgs, tune_seeds, workers)
    summary = summarize(rows_tune, all_refs)
    best_cfg = select_configs(summary)

    val_cfgs = {k: [(m, _params_of(best_cfg[k][m], grids)) for m in methods if m in best_cfg.get(k, {})] for k in ks}
    rows_val = run_stage("validation", refs_by_part["validation"], val_cfgs, validation_seeds, workers)
    summary += summarize(rows_val, all_refs)
    best_simple = pick_best_simple(summary, ks)

    write_csv(out_dir / "results.csv", rows_tune + rows_val)
    write_csv(out_dir / "summary.csv", summary)
    selected = {
        "date": out_dir.name, "ks": list(ks), "criterion": "(A1 + A2) / 2 на validation; при равенстве меньший разрыв moncayo; без привилегированных методов",
        "tuned_params": {str(k): {m: _params_of(s, grids) for m, s in best_cfg[k].items()} for k in ks if k in best_cfg},
        "best_simple_method": {str(k): {"method": s["method"], "params": _params_of(s, grids), "score": s["score"],
                                        "A1": s["A1_h1_share"], "A2": s["A2_h2_share"]} for k, s in best_simple.items()},
        "grids": grids, "tune_seeds": list(tune_seeds), "validation_seeds": list(validation_seeds),
    }
    (out_dir / "selected.json").write_text(json.dumps(selected, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    meta = {"n_tune": len(refs_by_part["tune"]), "n_validation": len(refs_by_part["validation"])}
    (out_dir / "report.md").write_text(render_report(out_dir.name, summary, best_cfg, best_simple, ks, meta), encoding="utf-8")
    return selected


def _params_of(s: dict, grids: dict[str, list[dict]]) -> dict:
    for p in grids[s["method"]]:
        if config_id(s["method"], p) == s["config"]:
            return p
    raise KeyError(s["config"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=datetime.date.today().isoformat())
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS))
    ap.add_argument("--methods", nargs="+", default=list(METHOD_NAMES), choices=list(PARAMS))
    ap.add_argument("--clusters", nargs="*", default=None, help="Ограничить цепями (для проверки).")
    ap.add_argument("--out-base", type=Path, default=OUT_BASE)
    args = ap.parse_args(argv)
    out = args.out_base / args.date
    if out.exists():
        print(f"Каталог {out} уже существует; укажите другую --date.", file=sys.stderr)
        return 2
    selected = tune(out, ks=tuple(args.ks), methods=tuple(args.methods), workers=args.workers,
                    limit_clusters=args.clusters)
    print(json.dumps(selected["best_simple_method"], ensure_ascii=False, indent=1))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
