"""Подсчёт гипотез D1–D3 по записям прогона. Пороги, α и правила заданы в docs/preregistration_D.md."""

from __future__ import annotations

from scipy.stats import beta, binom

from .data import TOLERANCES

ALPHA = 0.025
MAIN = str(TOLERANCES[0])
# Лучшее опубликованное, arXiv 2609.34427, табл. 1. Для OptMATH берётся целое число задач: 60,2% это 100 из 166.
PUBLISHED = {"optmath": ("D1", 100 / 166), "industryor": ("D2", 67 / 100)}
# Самое высокое найденное на любых версиях файлов: OptSkills (arXiv 2605.29829), ORPilot (arXiv 2605.02728). Только описательно.
BEST_FOUND = {"optmath": 0.6205, "industryor": 0.75}
SEEN = {("industryor", 99)}            # задача с id 100: обрывок условия и ответ видны были до заморозки


def binom_p(k: int, n: int, p0: float) -> float:
    """P(X >= k) при точности p0."""
    return float(binom.sf(k - 1, n, p0))


def interval(k: int, n: int, level: float = 0.95) -> list[float]:
    """Точный интервал Клоппера — Пирсона."""
    a = (1 - level) / 2
    return [0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))]


def holm(p: dict[str, float], alpha: float = ALPHA) -> dict[str, bool]:
    out, ok = {}, True
    for i, (name, value) in enumerate(sorted(p.items(), key=lambda x: x[1])):
        ok = ok and value <= alpha / (len(p) - i)
        out[name] = ok
    return out


def accuracy(rows: list[dict], dataset: str, condition: str, tol: str = MAIN, field: str = "correct") -> dict:
    x = [r[field][tol] for r in rows if r["dataset"] == dataset and r["condition"] == condition]
    k, n = sum(x), len(x)
    return {"k": k, "n": n, "acc": k / n, "ci95": interval(k, n)}


def mcnemar(rows: list[dict], tol: str = MAIN, field: str = "correct") -> dict:
    """Односторонний точный тест: solver лучше single на тех же задачах."""
    pairs: dict[tuple, dict] = {}
    for r in rows:
        pairs.setdefault((r["dataset"], r["index"]), {})[r["condition"]] = r[field][tol]
    if any(set(v) != {"single", "solver"} for v in pairs.values()):
        raise ValueError("есть задачи без пары условий")
    b = sum(v["solver"] and not v["single"] for v in pairs.values())
    c = sum(v["single"] and not v["solver"] for v in pairs.values())
    return {"solver_only": b, "single_only": c, "n": len(pairs), "p": binom_p(b, b + c, 0.5) if b + c else 1.0}


def tests(rows: list[dict], tol: str = MAIN, field: str = "correct") -> dict:
    out = {}
    for dataset, (name, p0) in PUBLISHED.items():
        a = accuracy(rows, dataset, "solver", tol, field)
        out[name] = a | {"dataset": dataset, "published": p0, "p": binom_p(a["k"], a["n"], p0)}
    for name, ok in holm({k: v["p"] for k, v in out.items()}).items():
        out[name]["confirmed"] = ok
    d3 = mcnemar(rows, tol, field)
    return out | {"D3": d3 | {"confirmed": d3["p"] <= ALPHA}}


def summarize(rows: list[dict]) -> dict:
    """Главный расчёт и заранее названные проверки: без засвеченной задачи, без учёта аудита, другие допуски, single."""
    unseen = [r for r in rows if (r["dataset"], r["index"]) not in SEEN]
    return {
        "main": tests(rows),
        "single": {d: accuracy(rows, d, "single") | {"published": PUBLISHED[d][1]} for d in PUBLISHED},
        "best_found": {d: {"value": v, "above": accuracy(rows, d, "solver")["acc"] > v,
                           "p": binom_p(accuracy(rows, d, "solver")["k"], accuracy(rows, d, "solver")["n"], v)}
                       for d, v in BEST_FOUND.items()},
        "without_seen_item": tests(unseen),
        "ignoring_audit": tests(rows, field="raw"),
        "tolerance": {str(t): tests(rows, str(t)) for t in TOLERANCES[1:]},
        "invalid": sum(not r["valid"] for r in rows),
        "not_answered": {c: sum(not r["answered"] for r in rows if r["condition"] == c) for c in ("single", "solver")},
        "runs_mean": sum(r["runs"] for r in rows if r["condition"] == "solver") / max(1, sum(r["condition"] == "solver" for r in rows)),
    }
