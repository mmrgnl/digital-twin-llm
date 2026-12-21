"""Итоговый анализ прогона: H1-H3 (кластерно, Холм), чувствительность, H4, H5, «на память», L1-L4.

    .venv/bin/python -m dtllm.tasks.gsm.analysis_report --run-id ID [--baseline coordinate_descent]
        [--p0-h1 0.5] [--p0-h2 0.2] [--invalid-as-failure] [--publish]

Читает `records.jsonl` (агенты, `runs.collect`) и `baseline_records.jsonl` (простые методы, `runs.baselines`) прогона,
эталоны единиц берёт из `runs.units`, пишет `analysis.md` и `analysis.json`.
- tune/validation/control: в `derived/experiments/gsm/<run_id>/`, краткая сводка в stdout.
- test: в закрытую папку `<closed>/runs/<run_id>/`; в stdout числа не печатаются. `--publish` копирует
  результат в `derived/...` (делать только после заморозки и аудита, это «открытие» test).

Определения (предрегистрация `docs/preregistration_A.md`): единица анализа кластер (исходная цепь); внутри единицы
среднее по повторам, внутри кластера среднее по единицам; H1 и H2 односторонний знаково-перестановочный критерий
против p0, H3 парная разность с простым методом (p-значение = максимум двух), поправка Холма. Доли эпизодов
приводятся только описательно. Недействительные по аудиту эпизоды (`valid: false`) исключаются; с
`--invalid-as-failure` они считаются неуспехом (правило «после трёх попыток»).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, median

from dtllm.tasks.gsm.analysis import (ALPHA, EPS, HypothesisResult, RunRecord, UnitReference, cluster_bootstrap_ci,
                                      cluster_scores, holm, one_sample_test, paired_test, signflip_pvalue)

P0_H1 = 0.5
P0_H2 = 0.2
PENALTY_GAP = 1.0          # разрыв, засчитываемый недопустимому решению во «взвешенном» среднем разрыве L1
DEFAULT_BASELINE = "coordinate_descent"
BASELINE_NOTES = {"coordinate_descent": "компаратор H3 (K-зависимый, без привилегий)",
                  "relaxation_round": "белый ящик (итерации решателя вне бюджета)",
                  "moncayo_polish": "привилегированный (решение уровня Moncayo), вне H3"}


@dataclass(frozen=True)
class UnitInfo:
    ref: UnitReference
    kind: str                       # original | copy
    n_stages: int
    status_moncayo: str | None      # статус точного эталона в модели moncayo (OPTIMAL | TIME_LIMIT | ...)
    status_corrected: str | None
    level_solution: dict | None = None


# ---------- чтение ----------

def read_rows(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def to_records(rows: list[dict], *, invalid_as_failure: bool = False) -> list[RunRecord]:
    out = []
    for r in rows:
        valid = r.get("valid", True)
        if not valid and not invalid_as_failure:
            continue
        cost = r["cost"] if valid else None
        out.append(RunRecord(r["cluster"], r["unit"], r["method"], r["repeat"], r["eval_model"], cost,
                             r.get("finished", True), r.get("parse_errors", 0)))
    return out


def _is_agent(method: str) -> bool:
    return method.startswith("agent_")


COST_MODES = ("hidden", "form")      # режимы скрытой стоимости A-v2; у A-v1 и пилотов метки без суффикса режима ("full")


def split_label(method: str) -> tuple[str, str, str]:
    """`agent_V3_haiku_hidden` -> (V3, haiku, hidden); метка без суффикса режима -> режим full."""
    parts = method.split("_")
    mode = parts[-1] if parts[-1] in COST_MODES else "full"
    core = parts[:-1] if mode != "full" else parts
    return core[1] if len(core) > 1 else "", core[-1], mode


# ---------- вспомогательное ----------

def _refs(infos: dict[str, UnitInfo], pred=lambda i: True) -> dict[str, UnitReference]:
    return {u: i.ref for u, i in infos.items() if pred(i)}


def _res(r: HypothesisResult, *, p0: float | None = None) -> dict:
    d = asdict(r)
    d["ci"] = list(r.ci)
    d["p_min"] = 2.0 ** -r.n_clusters if r.n_clusters else None
    if p0 is not None:
        d["p0"] = p0
    return d


def _estimate(scores: dict[str, float], seed: int = 0) -> dict:
    vals = [v for _, v in sorted(scores.items())]
    if not vals:
        return {"n_clusters": 0, "estimate": None, "ci": None}
    return {"n_clusters": len(vals), "estimate": fmean(vals), "ci": list(cluster_bootstrap_ci(vals, seed=seed))}


def _paired_estimate(a: dict[str, float], b: dict[str, float], seed: int = 0) -> dict:
    common = sorted(set(a) & set(b))
    diffs = [a[c] - b[c] for c in common]
    if not diffs:
        return {"n_clusters": 0, "estimate": None, "ci": None}
    return {"n_clusters": len(diffs), "estimate": fmean(diffs), "ci": list(cluster_bootstrap_ci(diffs, seed=seed))}


def _score(records, refs, hyp: str, method: str, share: bool = False) -> dict[str, float]:
    return cluster_scores(records, refs, hypothesis=hyp, method=method, share=share)


# ---------- подтверждающие гипотезы ----------

def confirmatory(records: list[RunRecord], refs_h1: dict, refs_h2: dict, *, method: str, baseline: str,
                 p0_h1: float, p0_h2: float, seed: int = 0) -> dict:
    """H1, H2, H3 для одного метода; refs_h1 и refs_h2 могут различаться (анализ чувствительности)."""
    h1 = one_sample_test("H1", _score(records, refs_h1, "H1", method), p0_h1, seed)
    h2 = one_sample_test("H2", _score(records, refs_h2, "H2", method), p0_h2, seed)
    rep = paired_test("H3_reproduction", _score(records, refs_h1, "H1", method), _score(records, refs_h1, "H1", baseline), seed)
    imp = paired_test("H3_improvement", _score(records, refs_h2, "H2", method), _score(records, refs_h2, "H2", baseline), seed)
    h3_p = max(rep.pvalue, imp.pvalue)
    reject = holm({"H1": h1.pvalue, "H2": h2.pvalue, "H3": h3_p})
    return {"H1": _res(h1, p0=p0_h1), "H2": _res(h2, p0=p0_h2),
            "H3": {"reproduction": _res(rep), "improvement": _res(imp), "pvalue": h3_p},
            "pvalues": {"H1": h1.pvalue, "H2": h2.pvalue, "H3": h3_p}, "reject_holm3": reject,
            "H2_share": _estimate(_score(records, refs_h2, "H2", method, share=True))}


def global_holm(per_method: dict[str, dict], alpha: float = ALPHA) -> dict[str, dict[str, bool]]:
    """Холм по всем гипотезам всех основных агентов вместе (3 гипотезы × число моделей): консервативная сводка."""
    ps = {f"{m}:{h}": res["pvalues"][h] for m, res in per_method.items() for h in ("H1", "H2", "H3")}
    rej = holm(ps, alpha)
    return {m: {h: rej[f"{m}:{h}"] for h in ("H1", "H2", "H3")} for m in per_method}


# ---------- описательные разделы ----------

def h4_block(records, infos, *, base: str, others: list[str]) -> list[dict]:
    """H4: V1, V2, V4 против V3 на оригиналах (парные разности по кластерам, оценка и интервал, без p-значения)."""
    refs = _refs(infos, lambda i: i.kind == "original")
    out = []
    for other in others:
        row = {"variant": other, "against": base}
        for hyp, key in (("H1", "A1"), ("H2", "A2")):
            a, b = _score(records, refs, hyp, other), _score(records, refs, hyp, base)
            row[key] = {"variant": _estimate(a), "base": _estimate(b), "diff": _paired_estimate(a, b)}
        out.append(row)
    return out


def size_groups(infos: dict[str, UnitInfo], clusters: list[str], n_groups: int = 3) -> list[dict]:
    """Кластеры по размеру исходной цепи на n_groups групп (по возрастанию, размеры почти равны)."""
    size = {}
    for c in clusters:
        orig = [i.n_stages for i in infos.values() if i.ref.cluster == c and i.kind == "original"]
        any_ = [i.n_stages for i in infos.values() if i.ref.cluster == c]
        size[c] = orig[0] if orig else (min(any_) if any_ else 0)
    order = sorted(clusters, key=lambda c: (size[c], c))
    groups = []
    for g in range(n_groups):
        part = order[g * len(order) // n_groups:(g + 1) * len(order) // n_groups]
        if part:
            groups.append({"clusters": part, "n_stages_min": min(size[c] for c in part),
                           "n_stages_max": max(size[c] for c in part)})
    return groups


def h5_block(records, infos, rows, *, models: dict[str, str]) -> dict:
    """H5: модель агента (haiku против sonnet) и размер цепи, описательно. models: метка -> короткое имя."""
    refs = _refs(infos)
    labels = list(models)
    out: dict = {"models": models}
    if len(labels) == 2:
        a, b = labels
        out["diff"] = {key: _paired_estimate(_score(records, refs, hyp, a), _score(records, refs, hyp, b))
                       for hyp, key in (("H1", "A1"), ("H2", "A2"))}
        out["first"], out["second"] = a, b
    clusters = sorted({r.cluster for r in records})
    groups = size_groups(infos, clusters)
    for g in groups:
        sub = {u: i for u, i in infos.items() if i.ref.cluster in set(g["clusters"])}
        g["by_method"] = {}
        for label in labels:
            gaps = _gaps(rows, sub, label, "moncayo")
            g["by_method"][label] = {
                "A1": _estimate(_score(records, _refs(sub), "H1", label)),
                "A2": _estimate(_score(records, _refs(sub), "H2", label)),
                "mean_gap_moncayo": fmean(gaps) if gaps else None}
    out["size_groups"] = groups
    return out


def memory_block(records, infos, *, methods: list[str], control: str) -> dict:
    """«На память»: оригиналы против копий внутри кластеров (разность оригинал минус копии); контроль — тот же
    показатель у простого метода (копии могут быть труднее сами по себе)."""
    orig, copy = _refs(infos, lambda i: i.kind == "original"), _refs(infos, lambda i: i.kind == "copy")
    out = {}
    for m in methods + [control]:
        row = {}
        for hyp, key in (("H1", "A1"), ("H2", "A2")):
            o, c = _score(records, orig, hyp, m), _score(records, copy, hyp, m)
            row[key] = {"originals": _estimate(o), "copies": _estimate(c), "diff_orig_minus_copy": _paired_estimate(o, c)}
        out[m] = row
    for m in methods:
        out[m]["diff_vs_control"] = {}
        for hyp, key in (("H1", "A1"), ("H2", "A2")):
            d_m = {k: _score(records, orig, hyp, m).get(k, math.nan) - _score(records, copy, hyp, m).get(k, math.nan)
                   for k in set(_score(records, orig, hyp, m)) & set(_score(records, copy, hyp, m))}
            d_c = {k: _score(records, orig, hyp, control).get(k, math.nan) - _score(records, copy, hyp, control).get(k, math.nan)
                   for k in set(_score(records, orig, hyp, control)) & set(_score(records, copy, hyp, control))}
            out[m]["diff_vs_control"][key] = _paired_estimate(d_m, d_c)
    return out


def _gaps(rows, infos, method: str, eval_model: str) -> list[float]:
    """Относительные разрывы допустимых итогов (по эталонам единиц): moncayo к ref_moncayo, corrected к best_corrected."""
    out = []
    for r in rows:
        if r["method"] != method or r["eval_model"] != eval_model or r["cost"] is None or not r.get("valid", True):
            continue
        info = infos.get(r["unit"])
        if info is None:
            continue
        ref = info.ref.ref_moncayo if eval_model == "moncayo" else info.ref.best_corrected
        out.append((r["cost"] - ref) / ref)
    return out


def _l2(r: dict, info: UnitInfo) -> float | None:
    sol, lev = r.get("solution"), info.level_solution
    if not sol or not lev:
        return None
    total = hit = 0
    for var in ("S", "SI"):
        for k, v in (lev.get(var) or {}).items():
            total += 1
            x = (sol.get(var) or {}).get(k)
            hit += int(x is not None and abs(x - v) < 1e-6)
    return hit / total if total else None


def l_block(rows, infos, stats: dict | None, methods: list[str]) -> list[dict]:
    """L1-L4 по (метод, модель оценки): разрыв, допустимость и ошибки, рычаги (диагностика), стоимость поиска."""
    out = []
    for m in methods:
        for model in ("moncayo", "corrected"):
            rs = [r for r in rows if r["method"] == m and r["eval_model"] == model and r["unit"] in infos]
            valid = [r for r in rs if r.get("valid", True)]
            if not rs:
                continue
            gaps = _gaps(rows, infos, m, model)
            ref_of = lambda r: (infos[r["unit"]].ref.ref_moncayo if model == "moncayo" else infos[r["unit"]].ref.best_corrected)
            pen = [((r["cost"] - ref_of(r)) / ref_of(r)) if r["cost"] is not None else PENALTY_GAP for r in valid]
            l2 = [v for v in (_l2(r, infos[r["unit"]]) for r in valid) if v is not None]
            row = {
                "method": m, "eval_model": model, "episodes": len(rs), "valid": len(valid),
                "invalid": len(rs) - len(valid),
                "L1": {"feasible_share": fmean(r["cost"] is not None for r in valid) if valid else None,
                       "mean_gap_feasible": fmean(gaps) if gaps else None,
                       "median_gap_feasible": median(gaps) if gaps else None,
                       "mean_gap_penalized": fmean(pen) if pen else None, "penalty": PENALTY_GAP},
                "L2": {"mean_share_matching_levels": fmean(l2) if l2 else None, "n": len(l2)},
                "L3": {"parse_error_share": fmean(r.get("parse_errors", 0) > 0 for r in valid) if valid else None,
                       "no_submit_share": fmean(not r.get("finished", True) for r in valid) if valid else None,
                       "form_share": fmean(r.get("audit_category") == "form" for r in valid) if valid else None},
                "L4": {"mean_evaluations": fmean(r.get("evaluations_used", 0) for r in valid) if valid else None,
                       "median_evaluations": median(r.get("evaluations_used", 0) for r in valid) if valid else None,
                       "median_calls": median(r["calls"] for r in valid if "calls" in r) if any("calls" in r for r in valid) else None,
                       "median_seconds": median(r["seconds"] for r in valid if "seconds" in r) if any("seconds" in r for r in valid) else None},
            }
            if stats:
                tk = [stats[r["episode"]] for r in valid if r.get("episode") in stats]
                if tk:
                    row["L4"]["median_output_tokens"] = median(t["output"] for t in tk)
                    row["L4"]["median_input_tokens"] = median(t["input"] + t.get("cache_create", 0) + t.get("cache_read", 0) for t in tk)
                    row["L4"]["median_agent_seconds"] = median(t["seconds"] for t in tk)
                    row["L4"]["episodes_with_stats"] = len(tk)
            out.append(row)
    return out


def baseline_table(records, infos, methods: list[str]) -> list[dict]:
    refs = _refs(infos)
    return [{"method": m, "note": BASELINE_NOTES.get(m, ""),
             "A1": _estimate(_score(records, refs, "H1", m)), "A2": _estimate(_score(records, refs, "H2", m))} for m in methods]


# ---------- режимы скрытой стоимости (A-v2) ----------

def _moded_blocks(res: dict, records, infos, rows, mains: list[str], methods: list[str], modes: list[str],
                  main_variant: str) -> dict:
    """H4 и H5 отдельно по режимам cost_info, описательное сравнение режимов (парно по кластерам), число оценок."""
    refs = _refs(infos)
    res["modes"] = modes
    res["H4"] = []
    res["H5"] = {}
    for mode in modes:
        in_mode = [m for m in mains if split_label(m)[2] == mode]
        res["H5"][mode] = h5_block(records, infos, rows, models={m: split_label(m)[1] for m in in_mode}) if in_mode else {}
        base = next((m for m in in_mode if split_label(m)[1] == "sonnet"), in_mode[0] if in_mode else None)
        abl = [m for m in methods if split_label(m)[2] == mode and split_label(m)[1] == "sonnet" and m not in mains]
        if base and abl:
            res["H4"] += [dict(r, mode=mode) for r in h4_block(records, infos, base=base, others=abl)]
    models = sorted({split_label(m)[1] for m in mains})
    cmp_rows = []
    for model in models:
        lab = {mode: next((m for m in mains if split_label(m)[1:] == (model, mode)), None) for mode in modes}
        if len(modes) < 2 or not all(lab.values()):
            continue
        a, b = modes[0], modes[1]       # sorted: form, hidden
        row = {"model": model, "first": b, "second": a}
        for hyp, key in (("H1", "A1"), ("H2", "A2")):
            ea, eb = _score(records, refs, hyp, lab[b]), _score(records, refs, hyp, lab[a])
            row[key] = {b: _estimate(ea), a: _estimate(eb), "diff": _paired_estimate(ea, eb)}
        cmp_rows.append(row)
    res["mode_comparison"] = cmp_rows
    ev = []
    for m in mains:
        v = [r.get("evaluations_used", 0) for r in rows if r["method"] == m and r.get("valid", True)]
        ev.append({"method": m, "model": split_label(m)[1], "mode": split_label(m)[2], "episodes": len(v),
                   "mean_evaluations": fmean(v) if v else None, "median_evaluations": median(v) if v else None})
    res["evaluations_by_mode"] = ev
    return res


# ---------- полный анализ ----------

def analyze_run(agent_rows: list[dict], baseline_rows: list[dict], infos: dict[str, UnitInfo], *,
                main_variant: str = "V3", baseline: str = DEFAULT_BASELINE, p0_h1: float = P0_H1, p0_h2: float = P0_H2,
                invalid_as_failure: bool = False, stats: dict | None = None, seed: int = 0) -> dict:
    rows = agent_rows + baseline_rows
    records = to_records(rows, invalid_as_failure=invalid_as_failure)
    methods = sorted({r["method"] for r in agent_rows})
    base_methods = sorted({r["method"] for r in baseline_rows})
    mains = [m for m in methods if m.startswith(f"agent_{main_variant}_")]
    refs_all = _refs(infos)
    opt_h1 = _refs(infos, lambda i: i.status_moncayo == "OPTIMAL")
    opt_h2 = _refs(infos, lambda i: i.status_corrected == "OPTIMAL")
    res: dict = {
        "alpha": ALPHA, "eps": EPS, "p0_h1": p0_h1, "p0_h2": p0_h2, "baseline": baseline, "main_variant": main_variant,
        "invalid_as_failure": invalid_as_failure,
        "inputs": {"agent_rows": len(agent_rows), "baseline_rows": len(baseline_rows),
                   "invalid_episodes": sum(not r.get("valid", True) for r in agent_rows),
                   "units": len(infos), "clusters": len({i.ref.cluster for i in infos.values()}),
                   "h2_selected_units": sum(i.ref.h2_selected for i in infos.values()),
                   "optimal_units_moncayo": len(opt_h1), "optimal_units_corrected": len(opt_h2) },
        "main_methods": mains,
    }
    if baseline not in base_methods:
        res["warning"] = f"в записях простых методов нет компаратора {baseline}: H3 не определена"
    res["confirmatory"] = {m: confirmatory(records, refs_all, refs_all, method=m, baseline=baseline, p0_h1=p0_h1,
                                           p0_h2=p0_h2, seed=seed) for m in mains}
    if mains:
        res["holm_global"] = global_holm(res["confirmatory"])
    res["sensitivity_optimal_only"] = {m: confirmatory(records, opt_h1, opt_h2, method=m, baseline=baseline, p0_h1=p0_h1,
                                                       p0_h2=p0_h2, seed=seed) for m in mains}
    modes = sorted({split_label(m)[2] for m in mains} - {"full"})
    if modes:
        res = _moded_blocks(res, records, infos, rows, mains, methods, modes, main_variant)
    else:
        base_main = next((m for m in mains if m.endswith("sonnet")), mains[0] if mains else None)
        abl = [m for m in methods if m.endswith("sonnet") and not m.startswith(f"agent_{main_variant}_")]
        res["H4"] = h4_block(records, infos, base=base_main, others=abl) if base_main and abl else []
        res["H5"] = h5_block(records, infos, rows, models={m: m.rsplit("_", 1)[-1] for m in mains}) if mains else {}
    if mains and baseline in base_methods:
        res["memory"] = memory_block(records, infos, methods=mains, control=baseline)
    res["baselines"] = baseline_table(records, infos, base_methods)
    res["agents_vs_baselines"] = {
        m: {b: {"A1_diff": _paired_estimate(_score(records, refs_all, "H1", m), _score(records, refs_all, "H1", b)),
                "A2_diff": _paired_estimate(_score(records, refs_all, "H2", m), _score(records, refs_all, "H2", b))}
            for b in base_methods} for m in mains}
    res["L"] = l_block(rows, infos, stats, methods + base_methods)
    res["agents_all"] = [{"method": m, "A1": _estimate(_score(records, refs_all, "H1", m)),
                          "A2": _estimate(_score(records, refs_all, "H2", m))} for m in methods]
    return res


# ---------- вывод ----------

def _p(v, d=1):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.{d}f}%"


def _ci(e: dict) -> str:
    if not e or e.get("estimate") is None:
        return "—"
    return f"{_p(e['estimate'])} [{_p(e['ci'][0])}; {_p(e['ci'][1])}] (n={e['n_clusters']})"


def _num(v, d: int = 1) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def _pv(v) -> str:
    return "—" if v is None else f"{v:.4g}"


def render_markdown(res: dict, title: str) -> str:
    L = [f"# Анализ прогона {title}", "",
         f"Кластерная статистика (кластер = исходная цепь), α = {res['alpha']} односторонний, поправка Холма; p0: H1 {res['p0_h1']}, "
         f"H2 {res['p0_h2']}; компаратор H3 `{res['baseline']}`; допуск {res['eps']}. Недействительные эпизоды: "
         f"{'считаются неуспехом' if res['invalid_as_failure'] else 'исключены'}. Доли эпизодов ниже только описательные.", ""]
    i = res["inputs"]
    L += [f"Вход: записей агентов {i['agent_rows']} (недействительных {i['invalid_episodes']}), простых методов {i['baseline_rows']}; "
          f"единиц {i['units']}, кластеров {i['clusters']}, единиц `h2_selected` {i['h2_selected_units']}; единиц с эталоном OPTIMAL: "
          f"moncayo {i['optimal_units_moncayo']}, corrected {i['optimal_units_corrected']}.", ""]
    if res.get("warning"):
        L += [f"**Предупреждение:** {res['warning']}", ""]
    L += ["## 1. Подтверждающие гипотезы (основной расчёт, эталоны как записаны)", "",
          "| агент | гипотеза | оценка [95% ДИ] | n кластеров | p | минимальное p | Холм (3) | Холм (все) |", "|---|---|---|---|---|---|---|---|"]
    for m, c in res["confirmatory"].items():
        g = res.get("holm_global", {}).get(m, {})
        for h in ("H1", "H2"):
            r = c[h]
            L.append(f"| {m} | {h} (p0 {r['p0']}) | {_p(r['estimate'])} [{_p(r['ci'][0])}; {_p(r['ci'][1])}] | {r['n_clusters']} | "
                     f"{_pv(r['pvalue'])} | {_pv(r['p_min'])} | {'отвергнута' if c['reject_holm3'][h] else 'нет'} | {'отвергнута' if g.get(h) else 'нет'} |")
        h3 = c["H3"]
        for key, name in (("reproduction", "H3 воспроизведение"), ("improvement", "H3 улучшение")):
            r = h3[key]
            L.append(f"| {m} | {name} (разность с {res['baseline']}) | {_p(r['estimate'])} [{_p(r['ci'][0])}; {_p(r['ci'][1])}] | "
                     f"{r['n_clusters']} | {_pv(r['pvalue'])} | {_pv(r['p_min'])} | | |")
        L.append(f"| {m} | H3 итог (максимум p) | | | {_pv(h3['pvalue'])} | | {'отвергнута' if c['reject_holm3']['H3'] else 'нет'} | {'отвергнута' if g.get('H3') else 'нет'} |")
        L.append(f"| {m} | H2 вторичная: доля найденного улучшения | {_ci(c['H2_share'])} | | | | | |")
    L += ["", "«Холм (3)»: поправка на три гипотезы одной модели агента; «Холм (все)»: консервативная поправка на все гипотезы всех основных агентов вместе.", ""]
    L += ["## 2. Анализ чувствительности: только единицы с эталоном OPTIMAL в соответствующей модели", "",
          "| агент | гипотеза | оценка [95% ДИ] | n кластеров | p | Холм (3) |", "|---|---|---|---|---|---|"]
    for m, c in res["sensitivity_optimal_only"].items():
        for h in ("H1", "H2"):
            r = c[h]
            L.append(f"| {m} | {h} | {_p(r['estimate'])} [{_p(r['ci'][0])}; {_p(r['ci'][1])}] | {r['n_clusters']} | {_pv(r['pvalue'])} | {'отвергнута' if c['reject_holm3'][h] else 'нет'} |")
        h3 = c["H3"]
        L.append(f"| {m} | H3 итог | воспроизведение {_p(h3['reproduction']['estimate'])}, улучшение {_p(h3['improvement']['estimate'])} | "
                 f"{h3['reproduction']['n_clusters']} / {h3['improvement']['n_clusters']} | {_pv(h3['pvalue'])} | {'отвергнута' if c['reject_holm3']['H3'] else 'нет'} |")
    L += ["", "## 3. Простые методы (описательно, оценка и интервал по кластерам)", "",
          "| метод | примечание | A1 (H1) | A2 (H2) |", "|---|---|---|---|"]
    for b in res["baselines"]:
        L.append(f"| {b['method']} | {b['note']} | {_ci(b['A1'])} | {_ci(b['A2'])} |")
    L += ["", "Агенты (все варианты):", "", "| метод | A1 (H1) | A2 (H2) |", "|---|---|---|"]
    for a in res["agents_all"]:
        L.append(f"| {a['method']} | {_ci(a['A1'])} | {_ci(a['A2'])} |")
    L += ["", "Разность агент минус метод (кластерные, без p-значений):", "", "| агент | метод | ΔA1 | ΔA2 |", "|---|---|---|---|"]
    for m, d in res["agents_vs_baselines"].items():
        for b, e in d.items():
            L.append(f"| {m} | {b} | {_ci(e['A1_diff'])} | {_ci(e['A2_diff'])} |")
    L += ["", "## 4. H4: V1, V2, V4 против V3 (sonnet, оригиналы; описательно)", ""]
    if res["H4"] and res.get("modes"):
        L += ["| режим | вариант | A1 вариант | A1 V3 | ΔA1 | A2 вариант | A2 V3 | ΔA2 |", "|---|---|---|---|---|---|---|---|"]
        for r in res["H4"]:
            L.append(f"| {r['mode']} | {r['variant']} | {_ci(r['A1']['variant'])} | {_ci(r['A1']['base'])} | {_ci(r['A1']['diff'])} | "
                     f"{_ci(r['A2']['variant'])} | {_ci(r['A2']['base'])} | {_ci(r['A2']['diff'])} |")
    elif res["H4"]:
        L += ["| вариант | A1 вариант | A1 V3 | ΔA1 | A2 вариант | A2 V3 | ΔA2 |", "|---|---|---|---|---|---|---|"]
        for r in res["H4"]:
            L.append(f"| {r['variant']} | {_ci(r['A1']['variant'])} | {_ci(r['A1']['base'])} | {_ci(r['A1']['diff'])} | "
                     f"{_ci(r['A2']['variant'])} | {_ci(r['A2']['base'])} | {_ci(r['A2']['diff'])} |")
    else:
        L.append("нет данных по абляциям.")
    L += ["", "## 5. H5: модель агента и размер цепи (описательно)", ""]
    h5s = [(None, res.get("H5") or {})] if not res.get("modes") else [(m, res["H5"].get(m) or {}) for m in res["modes"]]
    for mode, h5 in h5s:
        pre = f"Режим {mode}. " if mode else ""
        if h5.get("diff"):
            L.append(f"{pre}Разность {h5['first']} минус {h5['second']}: ΔA1 {_ci(h5['diff']['A1'])}; ΔA2 {_ci(h5['diff']['A2'])}.")
            L.append("")
        if h5.get("size_groups"):
            L += ["| группа по размеру | число стадий | кластеров | метод | A1 | A2 | средний разрыв moncayo |", "|---|---|---|---|---|---|---|"]
            for n, g in enumerate(h5["size_groups"], 1):
                for label, v in g["by_method"].items():
                    L.append(f"| {n} | {g['n_stages_min']}–{g['n_stages_max']} | {len(g['clusters'])} | {label} | {_ci(v['A1'])} | {_ci(v['A2'])} | {_p(v['mean_gap_moncayo'])} |")
            if mode:
                L.append("")
    L += ["", "## 6. Проверка «на память»: оригиналы (исходные id стадий) против копий (нейтральные id)", ""]
    if res.get("memory"):
        L += ["| метод | показатель | оригиналы | копии | оригиналы минус копии | то же минус контроль |", "|---|---|---|---|---|---|"]
        for m, row in res["memory"].items():
            for key in ("A1", "A2"):
                dvc = row.get("diff_vs_control", {}).get(key)
                L.append(f"| {m} | {key} | {_ci(row[key]['originals'])} | {_ci(row[key]['copies'])} | {_ci(row[key]['diff_orig_minus_copy'])} | {_ci(dvc) if dvc else 'контроль'} |")
        L += ["", "Контроль: простой метод компаратора (копии могут быть труднее сами по себе). Положительная разность сверх контроля указывает на возможную память модели, но не доказывает её."]
    else:
        L.append("нет данных.")
    L += ["", "## 7. L1–L4 по методам", "",
          "L1: доля допустимых итогов, средний и медианный разрыв допустимых (moncayo к ref_moncayo, corrected к best_corrected; отрицательный разрыв возможен при эталоне TIME_LIMIT), средний разрыв со штрафом "
          f"{_p(PENALTY_GAP, 0)} за недопустимый итог. L2: доля совпавших значений рычагов (S, SI) с решением уровня Moncayo, диагностика. L3: ошибки разбора, эпизоды без submit, нарушения формы. L4: оценки, вызовы, время, токены.", "",
          "| метод | оценка | эпизодов (недейств.) | допустимых | разрыв ср. / мед. | разрыв со штрафом | L2 | ошибки разбора | без submit | форма | evaluate ср. / мед. | токены вывод мед. | токены вход мед. | время, с мед. |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["L"]:
        a, l2, l3, l4 = r["L1"], r["L2"], r["L3"], r["L4"]
        t = l4.get("median_agent_seconds", l4.get("median_seconds"))
        L.append(f"| {r['method']} | {r['eval_model']} | {r['valid']} ({r['invalid']}) | {_p(a['feasible_share'])} | {_p(a['mean_gap_feasible'])} / {_p(a['median_gap_feasible'])} | "
                 f"{_p(a['mean_gap_penalized'])} | {_p(l2['mean_share_matching_levels'])} | {_p(l3['parse_error_share'])} | {_p(l3['no_submit_share'])} | {_p(l3['form_share'])} | "
                 f"{_num(l4['mean_evaluations'], 1)} / {_num(l4['median_evaluations'], 0)} | "
                 f"{_num(l4.get('median_output_tokens'), 0)} | {_num(l4.get('median_input_tokens'), 0)} | {_num(t, 0)} |")
    L.append("")
    if res.get("modes"):
        L += ["## 8. Режимы скрытой стоимости: hidden и form (описательно)", "",
              "Метки методов несут суффикс режима (`_hidden`, `_form`); гипотезы H1–H3 в разделах 1–2 проверяются отдельно для каждой пары "
              "(модель агента × режим), «Холм (3)» внутри пары, «Холм (все)» по всем парам вместе. Здесь разности режимов парно по кластерам, "
              "без p-значений.", "",
              "| модель | показатель | hidden | form | hidden минус form |", "|---|---|---|---|---|"]
        for r in res.get("mode_comparison", []):
            for key in ("A1", "A2"):
                e = r[key]
                L.append(f"| {r['model']} | {key} | {_ci(e['hidden'])} | {_ci(e['form'])} | {_ci(e['diff'])} |")
        L += ["", "Число оценок сервера на эпизод (L4) по режимам:", "", "| метод | модель | режим | эпизодов | оценок ср. | оценок мед. |", "|---|---|---|---|---|---|"]
        for r in res.get("evaluations_by_mode", []):
            L.append(f"| {r['method']} | {r['model']} | {r['mode']} | {r['episodes']} | {_num(r['mean_evaluations'], 2)} | {_num(r['median_evaluations'], 1)} |")
        L.append("")
    return "\n".join(L)


# ---------- контекст прогона ----------

def build_infos(episodes: list[dict], layout) -> dict[str, UnitInfo]:
    """Единицы прогона с эталонами, статусами точного решателя и размерами (читает эталоны; для test из закрытой папки)."""
    from dtllm.tasks.gsm.runs.units import MONCAYO_GROUP, Unit, unit_reference  # noqa: F401  (лениво: тяжёлые модули)

    infos: dict[str, UnitInfo] = {}
    for ep in episodes:
        uid = ep["unit"]
        if uid in infos:
            continue
        unit = Unit(uid, ep["cluster"], ep["part"], ep["kind"], Path(ep["canon"]))
        ref = unit_reference(unit, layout)
        infos[uid] = UnitInfo(ref.to_analysis(), unit.kind, len(unit.load_chain().stages),
                              _status(unit, "moncayo", layout), _status(unit, "corrected", layout), ref.level_solution)
    return infos


def _status(unit, model: str, layout) -> str | None:
    path = (layout.originals_ref / "exact" / model / f"chain_{unit.unit_id}.json" if unit.kind == "original"
            else layout.ref_path(unit.part, model, unit.unit_id))
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError):
        return None


def run_dirs_and_episodes(run_id: str, layout):
    from dtllm.tasks.gsm.runs.plan import RunDirs
    head = json.loads((layout.derived / "experiments" / "gsm" / run_id / "episodes.json").read_text(encoding="utf-8"))
    is_test = bool(head.get("test"))
    dirs = RunDirs.of(layout, run_id, is_test)
    episodes = json.loads((dirs.private / "episodes_private.json").read_text(encoding="utf-8"))["episodes"] if is_test else head["episodes"]
    return dirs, episodes, is_test, head


def analyze_dir(run_id: str, layout=None, *, baseline: str = DEFAULT_BASELINE, p0_h1: float = P0_H1, p0_h2: float = P0_H2,
                invalid_as_failure: bool = False, publish: bool = False) -> tuple[dict, Path, bool]:
    from dtllm.tasks.gsm.split.layout import Layout
    layout = layout or Layout.default()
    dirs, episodes, is_test, head = run_dirs_and_episodes(run_id, layout)
    agent_rows = read_rows(dirs.data / "records.jsonl")
    base_rows = read_rows(dirs.data / "baseline_records.jsonl")
    stats_path = dirs.data / "episode_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else None
    infos = build_infos(episodes, layout)
    res = analyze_run(agent_rows, base_rows, infos, baseline=baseline, p0_h1=p0_h1, p0_h2=p0_h2,
                      invalid_as_failure=invalid_as_failure, stats=stats)
    res["run_id"] = run_id
    res["plan_sha256"] = head.get("plan_sha256")
    res["prompt_sha256"] = head.get("prompt_sha256")
    md = render_markdown(res, run_id)
    out = dirs.data
    (out / "analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    (out / "analysis.md").write_text(md, encoding="utf-8")
    if is_test:
        (out / "analysis.md").chmod(0o600)
        (out / "analysis.json").chmod(0o600)
        if publish:
            for name in ("analysis.md", "analysis.json"):
                shutil.copy(out / name, dirs.public / name)
    return res, out, is_test


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--baseline", default=DEFAULT_BASELINE)
    ap.add_argument("--p0-h1", type=float, default=P0_H1)
    ap.add_argument("--p0-h2", type=float, default=P0_H2)
    ap.add_argument("--invalid-as-failure", action="store_true")
    ap.add_argument("--publish", action="store_true", help="test: скопировать результат из закрытой папки в derived/")
    args = ap.parse_args(argv)
    try:
        res, out, is_test = analyze_dir(args.run_id, baseline=args.baseline, p0_h1=args.p0_h1, p0_h2=args.p0_h2,
                                        invalid_as_failure=args.invalid_as_failure, publish=args.publish)
    except (OSError, ValueError, KeyError) as exc:
        print(f"analysis_report: {exc}", file=sys.stderr)
        return 1
    if is_test:
        print("test: анализ записан в закрытую папку" + (" и скопирован в derived/" if args.publish else "")
              + " (числа не печатаются).")
    else:
        print(out / "analysis.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
