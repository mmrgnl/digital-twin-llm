"""Итоговый анализ прогона C: H1-H3 (кластер = задача, Холм), решение, описательные показатели.

    .venv/bin/python -m dtllm.tasks.ihtc.analysis_report --run-id ID [--baseline local_search]
        [--p0-h1 0.5] [--p0-h2 0.2] [--invalid-as-failure] [--publish]

Читает `records.jsonl` (`runs.collect`) и `baseline_records.jsonl` (`runs.baselines`), пишет `analysis.md` и
`analysis.json` в каталог данных прогона (у test в закрытую папку; `--publish` копирует в derived/). В отчёт
попадают только агрегаты по задачам.

Определения:
- кластер это задача; внутри задачи среднее по повторам; модели агента проверяются отдельно;
- главный показатель: относительный разрыв (стоимость - оптимум) / оптимум, усечённый на 100%;
- H1: доля задач с разрывом не больше 5% выше p0_h1 (при повторах доля задачи это среднее 0/1);
- H2: то же на трудных задачах (`hard`), порог p0_h2;
- H3: разрыв агента меньше, чем у компаратора (лучший простой метод на validation): парная разность
  «компаратор минус агент» по задачам;
- все критерии: односторонний знаково-перестановочный, alpha 0,025, поправка Холма по H1-H3 внутри модели;
  95% бутстрап-интервалы по задачам;
- подтверждающий вывод (`decisions`): нулевая отвергнута и по Холму внутри модели, и по Холму сразу по всем
  моделям;
- недействительные по аудиту эпизоды исключаются; `--invalid-as-failure` засчитывает их разрывом 100% и пишет
  отдельные файлы `analysis_invalid_as_failure.*`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, median

from dtllm.tasks.gsm.analysis import ALPHA, HypothesisResult, cluster_bootstrap_ci, holm, one_sample_test, paired_test
from dtllm.tasks.ihtc.runs.collect import read_manifest, rel_gap, within
from dtllm.tasks.ihtc.runs.units import RunContext, list_run_units

P0_H1 = 0.5
P0_H2 = 0.2
HYPOTHESES = ("H1", "H2", "H3")
MIN_CELL = 2   # на test ячейки с одной задачей не печатаются: это были бы числа по отдельной задаче


@dataclass(frozen=True)
class UnitInfo:
    optimum: int
    start_cost: int
    hard: bool
    cell: str = "-"


# ---------- кластерные оценки ----------

def gap(row: dict, info: UnitInfo) -> float:
    return rel_gap(row["cost"], info.optimum)


def success(row: dict, info: UnitInfo) -> float:
    return float(within(row["cost"], info.optimum))


def exact(row: dict, info: UnitInfo) -> float:
    return float(row["cost"] == info.optimum)


def closed_share(row: dict, info: UnitInfo) -> float | None:
    """Доля закрытого запаса (старт - стоимость) / (старт - оптимум); отрицательна, если итог хуже старта."""
    if info.start_cost <= info.optimum or row["cost"] is None:
        return None
    return (info.start_cost - row["cost"]) / (info.start_cost - info.optimum)


def is_hard(info: UnitInfo) -> bool:
    return info.hard


def unit_scores(rows: list[dict], infos: dict[str, UnitInfo], method: str, value, pred=lambda i: True) -> dict[str, float]:
    """Задача -> среднее значение по повторам."""
    per_unit: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        info = infos.get(r["unit"])
        if r["method"] == method and info is not None and pred(info):
            v = value(r, info)
            if v is not None:
                per_unit[r["unit"]].append(v)
    return {u: fmean(vs) for u, vs in per_unit.items()}


def _estimate(scores: dict[str, float]) -> dict:
    vals = [v for _, v in sorted(scores.items())]
    if not vals:
        return {"n": 0, "estimate": None, "ci": None}
    return {"n": len(vals), "estimate": fmean(vals), "ci": list(cluster_bootstrap_ci(vals))}


def _res(r: HypothesisResult, p0: float | None = None) -> dict:
    d = asdict(r)
    if not r.n_clusters:
        d["estimate"] = None
    d["ci"] = list(r.ci) if r.n_clusters else None
    d["p_min"] = 2.0 ** -r.n_clusters if r.n_clusters else None
    if p0 is not None:
        d["p0"] = p0
    return d


def confirmatory(agent_rows, base_rows, infos, *, method: str, baseline: str, p0_h1: float = P0_H1,
                 p0_h2: float = P0_H2) -> dict:
    """H1, H2, H3 для одной модели агента и поправка Холма по трём."""
    h1 = one_sample_test("H1", unit_scores(agent_rows, infos, method, success), p0_h1, 0)
    h2 = one_sample_test("H2", unit_scores(agent_rows, infos, method, success, is_hard), p0_h2, 0)
    h3 = paired_test("H3", unit_scores(base_rows, infos, baseline, gap), unit_scores(agent_rows, infos, method, gap), 0)
    return {"H1": _res(h1, p0_h1), "H2": _res(h2, p0_h2), "H3": _res(h3),
            "reject_holm": holm({"H1": h1.pvalue, "H2": h2.pvalue, "H3": h3.pvalue})}


def global_holm(per_method: dict[str, dict]) -> dict[str, dict[str, bool]]:
    rej = holm({f"{m}:{h}": c[h]["pvalue"] for m, c in per_method.items() for h in HYPOTHESES})
    return {m: {h: rej[f"{m}:{h}"] for h in HYPOTHESES} for m in per_method}


def decisions(per_method: dict[str, dict]) -> dict[str, dict[str, bool]]:
    """Подтверждающий вывод: отвергнута по Холму внутри модели и по Холму по всем моделям сразу."""
    overall = global_holm(per_method)
    return {m: {h: bool(c["reject_holm"][h] and overall[m][h]) for h in HYPOTHESES} for m, c in per_method.items()}


# ---------- описательные показатели ----------

def outcome_row(rows, infos, method: str) -> dict:
    return {"method": method,
            "gap": _estimate(unit_scores(rows, infos, method, gap)),
            "h1": _estimate(unit_scores(rows, infos, method, success)),
            "h1_hard": _estimate(unit_scores(rows, infos, method, success, is_hard)),
            "optimal": _estimate(unit_scores(rows, infos, method, exact)),
            "closed": _estimate(unit_scores(rows, infos, method, closed_share))}


def process_row(rows: list[dict], method: str, stats: dict | None) -> dict:
    rs = [r for r in rows if r["method"] == method]

    def mean(key):
        return fmean(r[key] for r in rs)

    total = sum(r["evaluations_used"] for r in rs)
    kinds: dict[str, int] = defaultdict(int)
    for r in rs:
        for kind, n in r["violation_kinds"].items():
            kinds[kind] += n
    out = {"method": method, "episodes": len(rs),
           "feasible_eval_share": sum(r["feasible_evaluations"] for r in rs) / total if total else None,
           "mean_evaluations": mean("evaluations_used"), "median_evaluations": median(r["evaluations_used"] for r in rs),
           "mean_unused": mean("unused_evaluations"), "mean_best_at": mean("best_at"),
           "mean_after_best": mean("evals_after_best"),
           "submitted_start_share": fmean(r["finished"] and r["chosen"] == "start" for r in rs),
           "used_start_share": mean("used_start"), "no_submit_share": fmean(not r["finished"] for r in rs),
           "no_call": sum(r["no_call"] for r in rs), "start_fallback": sum(r["start_fallback"] for r in rs),
           "parse_error_share": fmean(r["parse_errors"] > 0 for r in rs),
           "form_share": fmean(r["audit_category"] == "form" for r in rs),
           "violation_kinds": dict(sorted(kinds.items())),
           "rejected_submits": sum(r.get("rejected_submits", 0) for r in rs),
           "batch_calls": sum(r.get("batch_calls", 0) for r in rs)}
    st = [stats[r["episode"]] for r in rs if stats and r["episode"] in stats]
    if st:
        out |= {"median_output_tokens": median(s["output"] for s in st),
                "median_input_tokens": median(s["input"] + s["cache_create"] + s["cache_read"] for s in st),
                "median_seconds": median(s["seconds"] for s in st)}
    return out


def cell_table(rows, infos, methods: list[str], min_units: int = 1) -> list[dict]:
    out = []
    for cell in sorted({i.cell for i in infos.values()}):
        for m in methods:
            scores = unit_scores(rows, infos, m, gap, lambda i: i.cell == cell)
            if len(scores) < min_units:
                continue
            ok = unit_scores(rows, infos, m, success, lambda i: i.cell == cell)
            out.append({"cell": cell, "method": m, "n": len(scores), "gap": fmean(scores.values()),
                        "h1": fmean(ok.values())})
    return out


def analyze_run(agent_rows: list[dict], base_rows: list[dict], infos: dict[str, UnitInfo], *, baseline: str,
                p0_h1: float = P0_H1, p0_h2: float = P0_H2, invalid_as_failure: bool = False,
                stats: dict | None = None, min_cell: int = 1) -> dict:
    rows = [r if r.get("valid", True) else {**r, "cost": None} for r in agent_rows
            if invalid_as_failure or r.get("valid", True)]
    methods = sorted({r["method"] for r in rows})
    base_methods = sorted({r["method"] for r in base_rows})
    if baseline not in base_methods:
        raise ValueError(f"компаратор {baseline!r} не найден среди простых методов {base_methods}")
    missing = set(infos) - {r["unit"] for r in base_rows if r["method"] == baseline}
    if missing:
        raise ValueError(f"у компаратора нет записей для части задач: {len(missing)}")
    start_rows = [{"unit": u, "method": "start", "cost": i.start_cost} for u, i in infos.items()]
    conf = {m: confirmatory(rows, base_rows, infos, method=m, baseline=baseline, p0_h1=p0_h1, p0_h2=p0_h2)
            for m in methods}
    refusals = []
    for m in methods:
        called = [r for r in rows if r["method"] == m and not r.get("no_call")]
        refusals.append({"method": m, "without_no_call": {
            "h1": _estimate(unit_scores(called, infos, m, success)),
            "h3": _estimate(_diff(unit_scores(base_rows, infos, baseline, gap), unit_scores(called, infos, m, gap)))}})
    all_rows = rows + base_rows + start_rows
    return {
        "composition": {"units": len(infos), "hard_units": sum(i.hard for i in infos.values()),
                        "agent_episodes": len(agent_rows),
                        "excluded_invalid": 0 if invalid_as_failure else len(agent_rows) - len(rows),
                        "invalid": sum(not r.get("valid", True) for r in agent_rows),
                        "baseline_records": len(base_rows)},
        "settings": {"baseline": baseline, "p0_h1": p0_h1, "p0_h2": p0_h2, "alpha": ALPHA,
                     "invalid_as_failure": invalid_as_failure},
        "confirmatory": conf, "global_holm": global_holm(conf), "decisions": decisions(conf),
        "outcomes": [outcome_row(rows, infos, m) for m in methods]
                    + [outcome_row(base_rows, infos, m) for m in base_methods] + [outcome_row(start_rows, infos, "start")],
        "process": [process_row(rows, m, stats) for m in methods],
        "refusals": refusals,
        "cells": cell_table(all_rows, infos, methods + base_methods + ["start"], min_cell),
    }


def _diff(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {u: a[u] - b[u] for u in set(a) & set(b)}


# ---------- вывод ----------

def _p(v) -> str:
    return "—" if v is None else f"{100 * v:.1f}%"


def _e(e: dict) -> str:
    return _p(e["estimate"]) + (f" [{100 * e['ci'][0]:.1f}; {100 * e['ci'][1]:.1f}]" if e.get("ci") else "")


def _n(v, d: int = 1) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def render_markdown(res: dict, title: str) -> str:
    c, s = res["composition"], res["settings"]
    L = [f"# Анализ прогона C: {title}", "",
         f"Задач {c['units']}, из них трудных {c['hard_units']}. Эпизодов агентов {c['agent_episodes']} (недействительных "
         f"по аудиту {c['invalid']}, исключено {c['excluded_invalid']}), записей простых методов {c['baseline_records']}. "
         f"Компаратор H3: `{s['baseline']}`; p0 для H1 {s['p0_h1']}, для H2 {s['p0_h2']}; порог (одностороннее) {s['alpha']}.",
         "", "## Подтверждающие гипотезы", "",
         "| метод | H1: доля (95% ДИ) | p | H2: доля на трудных (95% ДИ) | p | H3: разрыв компаратора минус агента (95% ДИ) | p | Холм (H1/H2/H3) |",
         "|---|---|---|---|---|---|---|---|"]
    yes = {True: "да", False: "нет"}
    for m, v in res["confirmatory"].items():
        L.append(f"| {m} | {_e(v['H1'])} (n={v['H1']['n_clusters']}) | {v['H1']['pvalue']:.4f} | {_e(v['H2'])} "
                 f"(n={v['H2']['n_clusters']}) | {v['H2']['pvalue']:.4f} | {_e(v['H3'])} | {v['H3']['pvalue']:.4f} | "
                 + "/".join(yes[v["reject_holm"][h]] for h in HYPOTHESES) + " |")
    L += ["", "**Решение** (Холм внутри модели и по всем моделям): " + "; ".join(
        f"{m}: " + ", ".join(f"{h} {'подтверждена' if v[h] else 'не подтверждена'}" for h in HYPOTHESES)
        for m, v in res["decisions"].items()), "",
        "## Итог по задачам (описательно)", "",
        "| метод | разрыв (95% ДИ) | разрыв <= 5% | то же на трудных | точный оптимум | доля закрытого запаса |",
        "|---|---|---|---|---|---|"]
    for o in res["outcomes"]:
        L.append(f"| {o['method']} | {_e(o['gap'])} | {_e(o['h1'])} | {_e(o['h1_hard'])} | {_e(o['optimal'])} | "
                 f"{_e(o['closed'])} |")
    L += ["", "## Ход эпизодов", "",
          "| метод | эпизодов | допустимых оценок | оценок (средн./медиана) | не использовано | лучшее на оценке | оценок после лучшего | сдали старт | итог = старт | без сдачи | без вызовов | ошибки | форма | токенов вывода | токенов ввода | секунд |",
          "|" + "---|" * 16]
    for p in res["process"]:
        L.append(f"| {p['method']} | {p['episodes']} | {_p(p['feasible_eval_share'])} | {_n(p['mean_evaluations'])} / "
                 f"{_n(p['median_evaluations'], 0)} | {_n(p['mean_unused'])} | {_n(p['mean_best_at'])} | "
                 f"{_n(p['mean_after_best'])} | {_p(p['submitted_start_share'])} | {_p(p['used_start_share'])} | "
                 f"{_p(p['no_submit_share'])} | {p['no_call']} | {_p(p['parse_error_share'])} | {_p(p['form_share'])} | "
                 f"{_n(p.get('median_output_tokens'), 0)} | {_n(p.get('median_input_tokens'), 0)} | "
                 f"{_n(p.get('median_seconds'), 0)} |")
    L += ["", "Нарушения в недопустимых оценках (сумма по эпизодам): " + "; ".join(
        f"{p['method']}: " + (", ".join(f"{k} {n}" for k, n in p["violation_kinds"].items()) or "нет")
        for p in res["process"]), "",
        "Отклонённых сдач и вызовов evaluate_batch (сумма по эпизодам): " + "; ".join(
        f"{p['method']}: {p['rejected_submits']} и {p['batch_calls']}" for p in res["process"]), "",
        "Без эпизодов без единого вызова (H1; разность H3): " + "; ".join(
        f"{r['method']}: {_e(r['without_no_call']['h1'])}; {_e(r['without_no_call']['h3'])}" for r in res["refusals"]),
        "", "## Ячейки размеров (пациенты, дни, палаты)", "", "| ячейка | метод | задач | разрыв | разрыв <= 5% |",
        "|---|---|---|---|---|"]
    L += [f"| {x['cell']} | {x['method']} | {x['n']} | {_p(x['gap'])} | {_p(x['h1'])} |" for x in res["cells"]]
    L.append("")
    return "\n".join(L)


# ---------- прогон ----------

def build_infos(unit_ids: set[str], ctx: RunContext, parts: tuple[str, ...]) -> dict[str, UnitInfo]:
    return {u.unit_id: UnitInfo(u.optimum, u.start_cost, u.hard, f"p{u.n_patients}d{u.days:02d}r{u.rooms}")
            for part in parts for u in list_run_units(part, ctx) if u.unit_id in unit_ids}


def _read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def analyze_dir(run_id: str, ctx: RunContext | None = None, *, baseline: str | None = None, p0_h1: float = P0_H1,
                p0_h2: float = P0_H2, invalid_as_failure: bool = False, publish: bool = False) -> tuple[dict, Path, bool]:
    ctx = ctx or RunContext.default()
    head, dirs, episodes = read_manifest(ctx, run_id)
    ctx = ctx.for_wave(head.get("wave", "v1"))
    is_test = bool(head.get("test"))
    agent_rows = _read_rows(dirs.data / "records.jsonl")
    base_rows = _read_rows(dirs.data / "baseline_records.jsonl")
    if len(agent_rows) != len(episodes):
        raise ValueError(f"записей агентов {len(agent_rows)}, эпизодов в манифесте {len(episodes)}: сначала runs.collect.")
    if not base_rows:
        raise ValueError("нет записей простых методов: сначала runs.baselines.")
    if baseline is None:
        baseline = json.loads((dirs.data / "baselines_meta.json").read_text(encoding="utf-8"))["best_method"]
        if baseline is None:
            raise ValueError("простые методы считались без --tune-dir: задайте компаратор через --baseline.")
    stats_path = dirs.data / "episode_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else None
    parts = ("test",) if is_test else tuple(sorted({e["part"] for e in episodes}))
    infos = build_infos({r["unit"] for r in agent_rows}, ctx, parts)
    res = analyze_run(agent_rows, base_rows, infos, baseline=baseline, p0_h1=p0_h1, p0_h2=p0_h2,
                      invalid_as_failure=invalid_as_failure, stats=stats, min_cell=MIN_CELL if is_test else 1)
    res |= {"run_id": run_id, "plan_sha256": head.get("plan_sha256"), "prompt_sha256": head.get("prompt_sha256"),
            "split_sha256": head.get("split_sha256")}
    out = dirs.data
    stem = "analysis_invalid_as_failure" if invalid_as_failure else "analysis"
    (out / f"{stem}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / f"{stem}.md").write_text(render_markdown(res, run_id), encoding="utf-8")
    if is_test:
        for name in (f"{stem}.md", f"{stem}.json"):
            (out / name).chmod(0o600)
            if publish:
                shutil.copy(out / name, dirs.public / name)
    return res, out, is_test


def main(argv: list[str] | None = None, ctx: RunContext | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--baseline", default=None, help="по умолчанию лучший по validation из baselines_tune")
    ap.add_argument("--p0-h1", type=float, default=P0_H1)
    ap.add_argument("--p0-h2", type=float, default=P0_H2)
    ap.add_argument("--invalid-as-failure", action="store_true")
    ap.add_argument("--publish", action="store_true", help="test: скопировать результат из закрытой папки в derived/")
    args = ap.parse_args(argv)
    try:
        _, out, is_test = analyze_dir(args.run_id, ctx, baseline=args.baseline, p0_h1=args.p0_h1, p0_h2=args.p0_h2,
                                      invalid_as_failure=args.invalid_as_failure, publish=args.publish)
    except (OSError, ValueError, KeyError) as exc:
        print(f"analysis_report: {exc}", file=sys.stderr)
        return 1
    if is_test:
        print("test: анализ записан в закрытую папку" + (" и скопирован в derived/" if args.publish else "")
              + " (числа не печатаются).")
    else:
        print(out / ("analysis_invalid_as_failure.md" if args.invalid_as_failure else "analysis.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
