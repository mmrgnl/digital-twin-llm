"""Итоговый анализ прогона B: H1-H3 (кластеры = исходные графы, Холм), чувствительность, «на память», L1-L4.

    .venv/bin/python -m dtllm.tasks.salbp.analysis_report --run-id ID [--baseline random_priority]
        [--p0-h1 0.5] [--p0-h2 0.2] [--invalid-as-failure] [--publish]

Читает `records.jsonl` (агенты, `runs.collect`) и `baseline_records.jsonl` (простые методы, `runs.baselines`),
эталоны единиц берёт из `runs.units`, пишет `analysis.md` и `analysis.json`. tune/validation: в
`derived/experiments/salbp/<run_id>/`; test: в закрытую папку B, числа в stdout не печатаются (`--publish`
копирует результат в `derived/`, делать только после заморозки и аудита).

Определения (раздел «Прогоны» в `docs/family_B.md`):
- единица анализа кластер = исходный граф (все такты графа Scholl, их оригиналы и копии; у Otto граф = экземпляр);
  внутри единицы среднее по повторам, внутри кластера среднее по единицам;
- успех эпизода: число станций равно доказанному оптимуму `m*` (меньше быть не может);
- H1: доля успехов по кластерам выше p0 (односторонний знаково-перестановочный критерий);
- H2 (B): то же на «трудных» единицах (лучшая из трёх простых эвристик не достигает `m*`) выше p0_h2: агент берёт
  оптимум там, где простая эвристика его не берёт. Копии ниже целевого уровня фильтра в H2 не входят (у них
  `heuristic_gap = 0`), в H1 и H3 входят;
- H3: агент не хуже лучшего простого метода с тем же K: парная разность по кластерам и на всех единицах
  (воспроизведение), и на трудных (улучшение); p-значение = максимум двух; Холм по H1, H2, H3;
- эпизод без единого вызова сервера (отказ модели начать) остаётся в основном расчёте как неуспех; отдельно
  печатаются их доля и H1, H3 без них (описательно);
- чувствительность (описательно, вне семьи Холма): только копии; копии, где `m*` отличается от `m*` оригинала
  (память об оригинале там не подсказывает ответ; считается при числе кластеров не меньше `MIN_CLUSTERS`);
- структурные метрики L2 вместо Жаккара: простой, индекс сглаженности `SI`, доля «плотных» станций (загрузка равна
  такту), доля станций агента, совпавших по составу со станциями эталона (диагностика: оптимумов много);
- недействительные по аудиту эпизоды исключаются; `--invalid-as-failure` засчитывает их неуспехом.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean, median

from dtllm.tasks.gsm.analysis import ALPHA, HypothesisResult, cluster_bootstrap_ci, holm, one_sample_test, paired_test
from dtllm.tasks.salbp.canon.load import Instance
from dtllm.tasks.salbp.model.evaluate import evaluate

P0_H1 = 0.5
P0_H2 = 0.2
DEFAULT_BASELINE = "random_priority"
MIN_CLUSTERS = 6   # меньше кластеров: одностороннее p не может быть ниже 0,025 (2^-5 = 0,031)
PENALTY_REL_GAP = 1.0   # относительный разрыв, засчитываемый недопустимому итогу
BASELINE_NOTES = {"random_priority": "компаратор H3 (лучший на validation при всех K)",
                  "priority_rules": "детерминированный, один запуск", "local_search": "локальный поиск",
                  "simulated_annealing": "отжиг"}


@dataclass(frozen=True)
class UnitInfo:
    cluster: str
    kind: str                       # original | copy
    n_tasks: int
    m_star: int
    hard: bool
    filter_passed: bool = True
    inst: Instance | None = field(default=None, compare=False, repr=False)
    ref_stations: tuple[frozenset, ...] = field(default=(), compare=False, repr=False)
    m_star_original: int | None = None   # m* исходного экземпляра (у оригинала равен m_star)


# ---------- чтение ----------

def read_rows(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare_rows(rows: list[dict], *, invalid_as_failure: bool = False) -> list[dict]:
    out = []
    for r in rows:
        if r.get("valid", True):
            out.append(r)
        elif invalid_as_failure:
            out.append({**r, "cost": None, "solution": None})
    return out


def is_agent(method: str) -> bool:
    return method.startswith("agent_")


# ---------- кластерные оценки ----------

def success(row: dict, info: UnitInfo) -> float:
    return 1.0 if row["cost"] is not None and row["cost"] <= info.m_star else 0.0


def cluster_scores(rows: list[dict], infos: dict[str, UnitInfo], method: str, *, pred=lambda i: True,
                   value=success, k: int | None = None) -> dict[str, float]:
    """Кластер -> среднее значение по единицам (внутри единицы среднее по повторам)."""
    per_unit: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        info = infos.get(r["unit"])
        if r["method"] != method or info is None or not pred(info) or (k is not None and r.get("k") != k):
            continue
        v = value(r, info)
        if v is not None:
            per_unit[(info.cluster, r["unit"])].append(v)
    per_cluster: dict[str, list[float]] = defaultdict(list)
    for (cluster, _), vs in per_unit.items():
        per_cluster[cluster].append(fmean(vs))
    return {c: fmean(vs) for c, vs in per_cluster.items()}


def is_hard(i: UnitInfo) -> bool:
    return i.hard


def is_strict(i: UnitInfo) -> bool:
    """Единицы без копий ниже целевого уровня фильтра (анализ чувствительности)."""
    return i.kind == "original" or i.filter_passed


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


def confirmatory(agent_rows, base_rows, infos, *, method: str, baseline: str, p0_h1: float, p0_h2: float,
                 k: int | None, pred=lambda i: True, seed: int = 0) -> dict:
    """H1, H2, H3 для одного метода агента; `pred` сужает единицы (анализ чувствительности)."""
    def hard(i):
        return pred(i) and is_hard(i)

    h1 = one_sample_test("H1", cluster_scores(agent_rows, infos, method, pred=pred), p0_h1, seed)
    h2 = one_sample_test("H2", cluster_scores(agent_rows, infos, method, pred=hard), p0_h2, seed)
    rep = paired_test("H3_reproduction", cluster_scores(agent_rows, infos, method, pred=pred),
                      cluster_scores(base_rows, infos, baseline, pred=pred, k=k), seed)
    imp = paired_test("H3_hard", cluster_scores(agent_rows, infos, method, pred=hard),
                      cluster_scores(base_rows, infos, baseline, pred=hard, k=k), seed)
    h3_p = max(rep.pvalue, imp.pvalue)
    reject = holm({"H1": h1.pvalue, "H2": h2.pvalue, "H3": h3_p})
    return {"H1": _res(h1, p0=p0_h1), "H2": _res(h2, p0=p0_h2),
            "H3": {"reproduction": _res(rep), "hard": _res(imp), "pvalue": h3_p}, "reject_holm": reject}


def global_holm(per_method: dict[str, dict], alpha: float = ALPHA) -> dict[str, dict[str, bool]]:
    p = {}
    for m, c in per_method.items():
        p[f"{m}:H1"], p[f"{m}:H2"], p[f"{m}:H3"] = c["H1"]["pvalue"], c["H2"]["pvalue"], c["H3"]["pvalue"]
    rej = holm(p, alpha)
    return {m: {h: rej[f"{m}:{h}"] for h in ("H1", "H2", "H3")} for m in per_method}


def decisions(res: dict) -> dict[str, dict[str, bool]]:
    """Решение по гипотезе: отвергнута нулевая и по Холму внутри модели, и по всем моделям, и только на копиях."""
    return {m: {h: bool(c["reject_holm"][h] and res["global_holm"][m][h]
                        and res["confirmatory_copies"].get(m, {"reject_holm": {}})["reject_holm"].get(h, False))
                for h in ("H1", "H2", "H3")} for m, c in res["confirmatory"].items()}


def is_copy(i: UnitInfo) -> bool:
    return i.kind == "copy"


def m_star_differs(i: UnitInfo) -> bool:
    return i.kind == "copy" and i.m_star_original is not None and i.m_star != i.m_star_original


# ---------- чувствительности и отказы (описательно) ----------

def _descriptive(agent_rows, base_rows, infos, *, method: str, baseline: str, k: int | None, pred,
                 seed: int = 0) -> dict:
    """H1 (доля) и H3 (разность с компаратором) на подмножестве единиц: оценки и интервалы, без критерия."""
    a = cluster_scores(agent_rows, infos, method, pred=pred)
    b = cluster_scores(base_rows, infos, baseline, pred=pred, k=k)
    return {"H1": _estimate(a, seed), "H3": _paired_estimate(a, b, seed)}


def subset_block(agent_rows, base_rows, infos, *, methods: list[str], baseline: str, k_of: dict, seed: int = 0) -> dict:
    n_diff = len({i.cluster for i in infos.values() if m_star_differs(i)})
    out: dict = {"copies": {}, "m_star_differs": {"clusters": n_diff, "min_clusters": MIN_CLUSTERS,
                                                  "computed": n_diff >= MIN_CLUSTERS, "methods": {}}}
    for m in methods:
        kw = dict(method=m, baseline=baseline, k=k_of[m], seed=seed)
        out["copies"][m] = _descriptive(agent_rows, base_rows, infos, pred=is_copy, **kw)
        if n_diff >= MIN_CLUSTERS:
            out["m_star_differs"]["methods"][m] = _descriptive(agent_rows, base_rows, infos, pred=m_star_differs, **kw)
    return out


def refusal_block(agent_rows, base_rows, infos, *, methods: list[str], baseline: str, k_of: dict, seed: int = 0) -> list[dict]:
    """Эпизоды без единого вызова сервера: доля и расчёт без них (основной расчёт считает их неуспехом)."""
    out = []
    for m in methods:
        rs = [r for r in agent_rows if r["method"] == m and r["unit"] in infos]
        called = [r for r in rs if r.get("calls") != 0]
        out.append({"method": m, "episodes": len(rs), "no_call": len(rs) - len(called),
                    "no_call_share": (len(rs) - len(called)) / len(rs) if rs else None,
                    "without_no_call": _descriptive(called, base_rows, infos, method=m, baseline=baseline, k=k_of[m],
                                                    pred=lambda i: True, seed=seed)})
    return out


# ---------- «на память», простые методы ----------

def memory_block(rows, infos, *, methods: list[str], k_of: dict[str, int | None]) -> list[dict]:
    """Оригиналы против копий: доля успехов (по кластерам с обоими видами единиц). Контроль: тот же показатель простого метода."""
    out = []
    for m in methods:
        o = cluster_scores(rows, infos, m, pred=lambda i: i.kind == "original", k=k_of.get(m))
        c = cluster_scores(rows, infos, m, pred=lambda i: i.kind == "copy", k=k_of.get(m))
        out.append({"method": m, "originals": _estimate(o), "copies": _estimate(c),
                    "original_minus_copy": _paired_estimate(o, c)})
    return out


def baseline_table(agent_rows, base_rows, infos, methods: list[str]) -> list[dict]:
    out = []
    for m in methods:
        ks = sorted({r["k"] for r in base_rows if r["method"] == m})
        for k in ks:
            out.append({"method": m, "k": k, "h1": _estimate(cluster_scores(base_rows, infos, m, k=k)),
                        "hard": _estimate(cluster_scores(base_rows, infos, m, pred=is_hard, k=k)),
                        "mean_gap": _mean_gap(base_rows, infos, m, k), "note": BASELINE_NOTES.get(m, "")})
    return out


def _mean_gap(rows, infos, method: str, k: int | None = None) -> float | None:
    gaps = cluster_scores(rows, infos, method, k=k, value=lambda r, i: None if r["cost"] is None else r["cost"] - i.m_star)
    return fmean(gaps.values()) if gaps else None


# ---------- L1-L4 ----------

def _rel_penalized(r: dict, i: UnitInfo) -> float:
    return PENALTY_REL_GAP if r["cost"] is None else (r["cost"] - i.m_star) / i.m_star


def l2_row(row: dict, info: UnitInfo) -> dict | None:
    """Структурные метрики итогового решения: простой, SI, доля плотных станций, совпадение станций с эталоном."""
    if info.inst is None or not row.get("solution"):
        return None
    sol = {int(k): v for k, v in row["solution"].items()}
    res = evaluate(info.inst, sol)
    if not res.feasible:
        return None
    stations: dict[int, set[int]] = defaultdict(set)
    for task, st in sol.items():
        stations[st].add(task)
    ref = set(info.ref_stations)
    match = fmean(frozenset(s) in ref for s in stations.values()) if ref else None
    return {"idle_share": res.idle_share, "smoothness": res.smoothness,
            "dense_share": fmean(load == info.inst.cycle_time for load in res.loads),
            "station_match": match}


def l_block(rows, infos, stats: dict | None, methods: list[str]) -> list[dict]:
    out = []
    for m in methods:
        rs = [r for r in rows if r["method"] == m and r["unit"] in infos]
        if not rs:
            continue
        feas = [r for r in rs if r["cost"] is not None]
        l2s = [x for r in rs if (x := l2_row(r, infos[r["unit"]])) is not None]
        agent = is_agent(m)
        st = [stats[r["episode"]] for r in rs if stats and r.get("episode") in stats] if agent else []
        entry = {
            "method": m, "episodes": len(rs),
            "L1": {"feasible_share": len(feas) / len(rs),
                   "optimum_share": fmean(success(r, infos[r["unit"]]) for r in rs),
                   "mean_gap_stations": fmean(r["cost"] - infos[r["unit"]].m_star for r in feas) if feas else None,
                   "mean_rel_gap_penalized": fmean(_rel_penalized(r, infos[r["unit"]]) for r in rs)},
            "L2": {k: fmean(x[k] for x in l2s if x[k] is not None) if any(x[k] is not None for x in l2s) else None
                   for k in ("idle_share", "smoothness", "dense_share", "station_match")} | {"n": len(l2s)},
        }
        if agent:
            infeas = [r.get("infeasible_evaluations", 0) for r in rs]
            evals = [r["evaluations_used"] for r in rs]
            kinds: dict[str, int] = defaultdict(int)
            for r in rs:
                for kind, n in (r.get("violation_kinds") or {}).items():
                    kinds[kind] += n
            entry["L3"] = {"parse_error_share": fmean(r["parse_errors"] > 0 for r in rs),
                           "no_submit_share": fmean(not r["finished"] for r in rs),
                           "form_share": fmean(r.get("audit_category") == "form" for r in rs),
                           "infeasible_eval_share": (sum(infeas) / sum(evals)) if sum(evals) else None,
                           "violation_kinds": dict(kinds)}
            entry["L4"] = {"mean_evaluations": fmean(evals), "median_evaluations": median(evals),
                           "mean_calls": fmean(r["calls"] for r in rs)}
            if st:
                entry["L4"] |= {"median_output_tokens": median(s["output"] for s in st),
                                "median_input_tokens": median(s["input"] + s["cache_create"] + s["cache_read"] for s in st),
                                "median_seconds": median(s["seconds"] for s in st)}
        else:
            entry["L4"] = {"mean_evaluations": fmean(r["evaluations_used"] for r in rs),
                           "mean_seconds": fmean(r.get("seconds", 0.0) for r in rs)}
        out.append(entry)
    return out


def analyze_run(agent_rows: list[dict], baseline_rows: list[dict], infos: dict[str, UnitInfo], *,
                baseline: str = DEFAULT_BASELINE, p0_h1: float = P0_H1, p0_h2: float = P0_H2,
                invalid_as_failure: bool = False, stats: dict | None = None, seed: int = 0) -> dict:
    a_all = prepare_rows(agent_rows, invalid_as_failure=invalid_as_failure)
    b_all = prepare_rows(baseline_rows)
    methods = sorted({r["method"] for r in a_all})
    primary = [m for m in methods if m.startswith("agent_V3_")] or methods
    k_of: dict[str, int | None] = {m: next((r["k"] for r in a_all if r["method"] == m), None) for m in methods}
    out: dict = {
        "composition": {
            "units": len(infos), "clusters": len({i.cluster for i in infos.values()}),
            "originals": sum(i.kind == "original" for i in infos.values()),
            "copies": sum(i.kind == "copy" for i in infos.values()),
            "hard_units": sum(i.hard for i in infos.values()),
            "copies_below_target_level": sum(i.kind == "copy" and not i.filter_passed for i in infos.values()),
            "agent_episodes": len(agent_rows),
            "excluded_invalid": 0 if invalid_as_failure else sum(not r.get("valid", True) for r in agent_rows),
            "baseline_records": len(baseline_rows)},
        "settings": {"baseline": baseline, "p0_h1": p0_h1, "p0_h2": p0_h2, "alpha": ALPHA,
                     "invalid_as_failure": invalid_as_failure, "primary_methods": primary},
        "confirmatory": {}, "confirmatory_copies": {}, "sensitivity_strict": {},
    }
    base_names = sorted({r["method"] for r in b_all})
    if baseline not in base_names and b_all:
        raise ValueError(f"компаратор {baseline!r} не найден среди простых методов {base_names}")
    for m in primary:
        if not b_all:
            continue
        out["confirmatory"][m] = confirmatory(a_all, b_all, infos, method=m, baseline=baseline, p0_h1=p0_h1,
                                              p0_h2=p0_h2, k=k_of[m], seed=seed)
        out["sensitivity_strict"][m] = confirmatory(a_all, b_all, infos, method=m, baseline=baseline, p0_h1=p0_h1,
                                                    p0_h2=p0_h2, k=k_of[m], pred=is_strict, seed=seed)
        if any(is_copy(i) and is_hard(i) for i in infos.values()):
            out["confirmatory_copies"][m] = confirmatory(a_all, b_all, infos, method=m, baseline=baseline, p0_h1=p0_h1,
                                                         p0_h2=p0_h2, k=k_of[m], pred=is_copy, seed=seed)
    if out["confirmatory"]:
        out["global_holm"] = global_holm(out["confirmatory"])
        out["decisions"] = decisions(out)
    out["subsets"] = subset_block(a_all, b_all, infos, methods=methods, baseline=baseline, k_of=k_of, seed=seed)
    out["refusals"] = refusal_block(a_all, b_all, infos, methods=methods, baseline=baseline, k_of=k_of, seed=seed)
    out["h1_only"] = {m: _estimate(cluster_scores(a_all, infos, m)) for m in methods}
    out["hard_only"] = {m: _estimate(cluster_scores(a_all, infos, m, pred=is_hard)) for m in methods}
    out["baselines"] = baseline_table(a_all, b_all, infos, base_names)
    out["memory"] = memory_block(a_all, infos, methods=methods, k_of=k_of) + \
        [dict(x, control=True) for x in memory_block(b_all, infos, methods=base_names, k_of={m: None for m in base_names})]
    out["metrics"] = l_block(a_all, infos, stats, methods) + l_block(b_all, infos, None, base_names)
    return out


# ---------- вывод ----------

def _p(v, d=1):
    return "—" if v is None else f"{100 * v:.{d}f}%"


def _ci(e: dict) -> str:
    return "—" if not e.get("ci") else f"[{100 * e['ci'][0]:.1f}; {100 * e['ci'][1]:.1f}]"


def _num(v, d: int = 1) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def _pv(v) -> str:
    return "—" if v is None else f"{v:.4f}"


def render_markdown(res: dict, title: str) -> str:
    c, s = res["composition"], res["settings"]
    L = [f"# Анализ прогона B: {title}", "",
         f"Единиц {c['units']} (оригиналов {c['originals']}, копий {c['copies']}, из них ниже целевого уровня фильтра "
         f"{c['copies_below_target_level']}), кластеров-графов {c['clusters']}, «трудных» единиц {c['hard_units']}. "
         f"Эпизодов агентов {c['agent_episodes']} (исключено недействительных по аудиту {c['excluded_invalid']}), записей "
         f"простых методов {c['baseline_records']}. Компаратор H3: `{s['baseline']}`; p0 для H1 {s['p0_h1']}, для H2 "
         f"{s['p0_h2']}; порог (одностороннее) {s['alpha']}. Успех эпизода: число станций равно доказанному оптимуму.", ""]
    for name, key in (("Подтверждающие гипотезы", "confirmatory"),
                      ("Подтверждающие гипотезы: только копии", "confirmatory_copies"),
                      ("Чувствительность: без копий ниже целевого уровня фильтра", "sensitivity_strict")):
        if not res[key]:
            continue
        L += [f"## {name}", "",
              "| метод | H1: доля (95% ДИ) | p | H2: доля на трудных (95% ДИ) | p | H3: разность, все | H3: разность, трудные | p (макс.) | Холм (H1/H2/H3) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m, v in res[key].items():
            h1, h2, h3 = v["H1"], v["H2"], v["H3"]
            r = v["reject_holm"]
            L.append(f"| {m} | {_p(h1['estimate'])} {_ci(h1)} (n={h1['n_clusters']}) | {_pv(h1['pvalue'])} | "
                     f"{_p(h2['estimate'])} {_ci(h2)} (n={h2['n_clusters']}) | {_pv(h2['pvalue'])} | "
                     f"{_p(h3['reproduction']['estimate'])} | {_p(h3['hard']['estimate'])} | {_pv(h3['pvalue'])} | "
                     f"{'да' if r['H1'] else 'нет'}/{'да' if r['H2'] else 'нет'}/{'да' if r['H3'] else 'нет'} |")
        L.append("")
    if res.get("global_holm"):
        L += ["Холм по всем методам агента сразу: " + "; ".join(
            f"{m}: " + "/".join("да" if v[h] else "нет" for h in ("H1", "H2", "H3")) for m, v in res["global_holm"].items()), ""]
    if res.get("decisions"):
        L += ["**Решение** (Холм внутри модели, по всем моделям и только на копиях): " + "; ".join(
            f"{m}: " + ", ".join(f"{h} {'подтверждена' if v[h] else 'не подтверждена'}" for h in ("H1", "H2", "H3"))
            for m, v in res["decisions"].items()), ""]
    sub = res["subsets"]
    diff = sub["m_star_differs"]
    L += ["## Чувствительность к памяти (описательно, без критерия)", "",
          "| подмножество | метод | H1: доля (95% ДИ) | кластеров | H3: разность (95% ДИ) |", "|---|---|---|---|---|"]
    for name, block in (("только копии", sub["copies"]), ("копии с m*, отличным от оригинала", diff["methods"])):
        for m, v in block.items():
            L.append(f"| {name} | {m} | {_p(v['H1']['estimate'])} {_ci(v['H1'])} | {v['H1']['n_clusters']} | "
                     f"{_p(v['H3']['estimate'])} {_ci(v['H3'])} |")
    if not diff["computed"]:
        L += ["", f"Копии с m*, отличным от оригинала: кластеров {diff['clusters']}, меньше {diff['min_clusters']}; "
              "не считается."]
    L += ["", "## Эпизоды без единого вызова сервера", "",
          "| метод | эпизодов | без вызовов | H1 без них (95% ДИ) | H3 без них |", "|---|---|---|---|---|"]
    for e in res["refusals"]:
        v = e["without_no_call"]
        L.append(f"| {e['method']} | {e['episodes']} | {e['no_call']} ({_p(e['no_call_share'])}) | "
                 f"{_p(v['H1']['estimate'])} {_ci(v['H1'])} | {_p(v['H3']['estimate'])} {_ci(v['H3'])} |")
    L += ["", "## Простые методы (тот же K, описательно)", "", "| метод | K | доля m = m* (ДИ) | доля на трудных | средний разрыв, станций | заметка |",
          "|---|---|---|---|---|---|"]
    for b in res["baselines"]:
        L.append(f"| {b['method']} | {b['k']} | {_p(b['h1']['estimate'])} {_ci(b['h1'])} | {_p(b['hard']['estimate'])} | "
                 f"{_num(b['mean_gap'], 2)} | {b['note']} |")
    L += ["", "## На память: оригиналы против копий (доля m = m*, по кластерам)", "",
          "| метод | оригиналы | копии | разность (оригиналы − копии) |", "|---|---|---|---|"]
    for m in res["memory"]:
        L.append(f"| {m['method']}{' (контроль)' if m.get('control') else ''} | {_p(m['originals']['estimate'])} | "
                 f"{_p(m['copies']['estimate'])} | {_p(m['original_minus_copy']['estimate'])} {_ci(m['original_minus_copy'])} |")
    L += ["", "## Метрики L1-L4", "",
          "| метод | допустимо | m = m* | разрыв, станций | разрыв со штрафом | простой | SI | плотные станции | станции как у эталона |",
          "|---|---|---|---|---|---|---|---|---|"]
    for e in res["metrics"]:
        a, b = e["L1"], e["L2"]
        L.append(f"| {e['method']} | {_p(a['feasible_share'])} | {_p(a['optimum_share'])} | {_num(a['mean_gap_stations'], 2)} | "
                 f"{_p(a['mean_rel_gap_penalized'])} | {_p(b['idle_share'])} | {_num(b['smoothness'], 1)} | "
                 f"{_p(b['dense_share'])} | {_p(b['station_match'])} |")
    L += ["", "| метод агента | ошибки разбора | без submit | форма | недопустимых оценок | оценок (средн./медиана) | вызовов | токенов вывода (мед.) | токенов ввода (мед.) | секунд (мед.) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for e in res["metrics"]:
        if "L3" not in e:
            continue
        a, b = e["L3"], e["L4"]
        L.append(f"| {e['method']} | {_p(a['parse_error_share'])} | {_p(a['no_submit_share'])} | {_p(a['form_share'])} | "
                 f"{_p(a['infeasible_eval_share'])} | {_num(b['mean_evaluations'])} / {_num(b['median_evaluations'], 0)} | "
                 f"{_num(b['mean_calls'])} | {_num(b.get('median_output_tokens'), 0)} | {_num(b.get('median_input_tokens'), 0)} | "
                 f"{_num(b.get('median_seconds'), 0)} |")
    L.append("")
    return "\n".join(L)


# ---------- контекст прогона ----------

def build_infos(unit_ids: set[str], ctx, parts: tuple[str, ...]) -> dict[str, UnitInfo]:
    """Единицы с эталонами по списку нужных id; `parts`: у открытого прогона tune и validation, у test только test
    (закрытая папка читается только для test)."""
    from dtllm.tasks.salbp.runs.units import list_run_units
    infos: dict[str, UnitInfo] = {}
    for part in parts:
        units = list_run_units(part, ctx)
        originals = {u.unit_id: u.m_star for u in units if u.kind == "original"}
        for u in units:
            if u.unit_id in unit_ids and u.unit_id not in infos:
                ref = tuple(frozenset(t for t, s in u.reference_assignment().items() if s == k)
                            for k in sorted(set(u.reference_assignment().values())))
                infos[u.unit_id] = UnitInfo(u.cluster, u.kind, u.n_tasks, u.m_star, u.hard, u.filter_passed, u.load(), ref,
                                            originals.get(u.instance))
    return infos


def analyze_dir(run_id: str, ctx=None, *, baseline: str = DEFAULT_BASELINE, p0_h1: float = P0_H1, p0_h2: float = P0_H2,
                invalid_as_failure: bool = False, publish: bool = False) -> tuple[dict, Path, bool]:
    from dtllm.tasks.salbp.runs.collect import read_manifest
    from dtllm.tasks.salbp.runs.units import RunContext
    ctx = ctx or RunContext.default()
    head, dirs, episodes = read_manifest(ctx, run_id)
    is_test = bool(head.get("test"))
    agent_rows = read_rows(dirs.data / "records.jsonl")
    base_rows = read_rows(dirs.data / "baseline_records.jsonl")
    # пустой или неполный вход не должен давать «успешный» анализ (урок test A-v2)
    if len(agent_rows) != len(episodes):
        raise ValueError(f"записей агентов {len(agent_rows)}, эпизодов в манифесте {len(episodes)}: сначала "
                         f"runs.collect (каталог данных {dirs.data}).")
    if not base_rows:
        raise ValueError(f"нет записей простых методов в {dirs.data}: сначала runs.baselines.")
    stats_path = dirs.data / "episode_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else None
    infos = build_infos({r["unit"] for r in agent_rows + base_rows}, ctx, ("test",) if is_test else ("tune", "validation"))
    res = analyze_run(agent_rows, base_rows, infos, baseline=baseline, p0_h1=p0_h1, p0_h2=p0_h2,
                      invalid_as_failure=invalid_as_failure, stats=stats)
    res["run_id"], res["plan_sha256"], res["prompt_sha256"] = run_id, head.get("plan_sha256"), head.get("prompt_sha256")
    out = dirs.data
    (out / "analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    (out / "analysis.md").write_text(render_markdown(res, run_id), encoding="utf-8")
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
