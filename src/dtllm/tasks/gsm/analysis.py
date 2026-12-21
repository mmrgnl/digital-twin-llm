"""Подсчёт H1, H2, H3 по записям прогонов (предрегистрация `docs/preregistration_A.md`).

Формат записи прогона (`RunRecord`): один эпизод агента или один запуск базового метода.
- `cluster`: номер исходной цепи (единица кластеризации); `unit`: оригинал или копия (id цепи);
- `method`: `agent` или имя базового метода; `repeat`: номер повтора; `eval_model`: `moncayo` или `corrected`;
- `cost`: стоимость лучшего допустимого решения за эпизод в оценщике модели `eval_model`
  (`None`, если допустимого решения нет); правило «нет submit/finish -> засчитывается best» применяется
  до записи (cost = best), флаг `finished` фиксирует, был ли явный submit/finish;
- `parse_errors`: число ошибок разбора вызовов инструментов (считается отдельной метрикой, в успех не входит).

Эталон единицы (`UnitReference`): `ref_moncayo` (H1: стоимость решения Moncayo 35min у оригинала,
лучшая в moncayo у копии), `level_corrected` (стоимость «решения уровня Moncayo» в corrected),
`best_corrected` (точный оптимум или лучшая известная стоимость в corrected), `h2_selected`.

Статистика: кластеризация по исходной цепи (среднее по единицам кластера, внутри единицы среднее по
повторам), односторонний знаково-перестановочный критерий по кластерам, кластерный бутстреп для
доверительного интервала, поправка Холма на H1-H3. Реальных результатов test в тестах нет.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean

EPS = 1e-4          # относительный допуск H1 и порог улучшения H2
ALPHA = 0.025       # одностороннее
H3_FAMILY = ("H1", "H2", "H3")


@dataclass(frozen=True)
class RunRecord:
    cluster: str
    unit: str
    method: str
    repeat: int
    eval_model: str
    cost: float | None
    finished: bool = True
    parse_errors: int = 0


@dataclass(frozen=True)
class UnitReference:
    unit: str
    cluster: str
    ref_moncayo: float
    level_corrected: float
    best_corrected: float
    h2_selected: bool


# ---------- успех на уровне запуска ----------

def h1_success(cost: float | None, ref_moncayo: float, eps: float = EPS) -> bool:
    """H1: допустимое решение не дороже эталона более чем на eps (относительно)."""
    return cost is not None and cost <= ref_moncayo * (1.0 + eps)


def h2_success(cost: float | None, level_corrected: float, eps: float = EPS) -> bool:
    """H2 (основная): допустимое решение дешевле решения уровня Moncayo больше чем на eps."""
    return cost is not None and cost < level_corrected * (1.0 - eps)


def h2_share(cost: float | None, level_corrected: float, best_corrected: float) -> float:
    """H2 (вторичная): доля найденного улучшения (level - cost) / (level - best), обрезка до [0, 1];
    недопустимое решение даёт 0; если улучшать нечего (level <= best), доля 0."""
    if cost is None or level_corrected - best_corrected <= 0:
        return 0.0
    return min(1.0, max(0.0, (level_corrected - cost) / (level_corrected - best_corrected)))


# ---------- агрегирование по кластерам ----------

def _unit_means(values: list[tuple[str, str, float]]) -> dict[str, float]:
    """[(cluster, unit, value)] -> кластер -> среднее по единицам (внутри единицы среднее по повторам)."""
    per_unit: dict[tuple[str, str], list[float]] = defaultdict(list)
    for cluster, unit, v in values:
        per_unit[(cluster, unit)].append(v)
    per_cluster: dict[str, list[float]] = defaultdict(list)
    for (cluster, _), vs in per_unit.items():
        per_cluster[cluster].append(fmean(vs))
    return {c: fmean(vs) for c, vs in per_cluster.items()}


def cluster_scores(records: list[RunRecord], refs: dict[str, UnitReference], *, hypothesis: str,
                   method: str, eval_model: str | None = None, share: bool = False) -> dict[str, float]:
    """Кластер -> средний результат метода. hypothesis: 'H1' (moncayo) или 'H2' (corrected, только h2_selected)."""
    model = eval_model or ("moncayo" if hypothesis == "H1" else "corrected")
    vals = []
    for r in records:
        if r.method != method or r.eval_model != model:
            continue
        ref = refs.get(r.unit)
        if ref is None:
            continue
        if hypothesis == "H1":
            vals.append((r.cluster, r.unit, 1.0 if h1_success(r.cost, ref.ref_moncayo) else 0.0))
        elif hypothesis == "H2":
            if not ref.h2_selected:
                continue
            v = h2_share(r.cost, ref.level_corrected, ref.best_corrected) if share \
                else (1.0 if h2_success(r.cost, ref.level_corrected) else 0.0)
            vals.append((r.cluster, r.unit, v))
        else:
            raise ValueError(hypothesis)
    return _unit_means(vals)


def parse_error_rate(records: list[RunRecord], method: str) -> float:
    rs = [r for r in records if r.method == method]
    return fmean([1.0 if r.parse_errors > 0 else 0.0 for r in rs]) if rs else float("nan")


def unfinished_rate(records: list[RunRecord], method: str) -> float:
    rs = [r for r in records if r.method == method]
    return fmean([0.0 if r.finished else 1.0 for r in rs]) if rs else float("nan")


# ---------- критерии ----------

def signflip_pvalue(diffs: list[float], *, n_mc: int = 200_000, seed: int = 0, exact_max: int = 16) -> float:
    """Односторонний знаково-перестановочный критерий: H0 симметрия вокруг 0, H1 среднее > 0.
    Точный перебор при n <= exact_max (нулевые разности вклада не дают), иначе Монте-Карло."""
    d = [x for x in diffs if abs(x) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0
    obs = sum(d)
    tol = 1e-12 * max(1.0, sum(abs(x) for x in d))
    if n <= exact_max:
        total = 1 << n
        hits = 0
        for mask in range(total):
            s = 0.0
            for i in range(n):
                s += d[i] if (mask >> i) & 1 else -d[i]
            if s >= obs - tol:
                hits += 1
        return hits / total
    rng = random.Random(seed)
    hits = 1
    for _ in range(n_mc):
        s = sum(x if rng.getrandbits(1) else -x for x in d)
        if s >= obs - tol:
            hits += 1
    return hits / (n_mc + 1)


def cluster_bootstrap_ci(values: list[float], *, n_boot: int = 10_000, seed: int = 0,
                         level: float = 0.95) -> tuple[float, float]:
    """Процентильный кластерный бутстреп среднего по кластерам (двусторонний интервал)."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    lo = means[int((1 - level) / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 + level) / 2 * n_boot))]
    return (lo, hi)


def holm(pvalues: dict[str, float], alpha: float = ALPHA) -> dict[str, bool]:
    """Поправка Холма: имя -> отвергнута ли нулевая гипотеза."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m = len(order)
    out = {k: False for k in order}
    for rank, k in enumerate(order):
        if pvalues[k] <= alpha / (m - rank):
            out[k] = True
        else:
            break
    return out


# ---------- сами гипотезы ----------

@dataclass(frozen=True)
class HypothesisResult:
    name: str
    n_clusters: int
    estimate: float
    ci: tuple[float, float]
    pvalue: float


def _one_sample(name: str, scores: dict[str, float], p0: float, seed: int) -> HypothesisResult:
    vals = [v for _, v in sorted(scores.items())]
    return HypothesisResult(name, len(vals), fmean(vals) if vals else float("nan"),
                      cluster_bootstrap_ci(vals, seed=seed), signflip_pvalue([v - p0 for v in vals], seed=seed))


def _paired(name: str, a: dict[str, float], b: dict[str, float], seed: int) -> HypothesisResult:
    common = sorted(set(a) & set(b))
    diffs = [a[c] - b[c] for c in common]
    return HypothesisResult(name, len(common), fmean(diffs) if diffs else float("nan"),
                      cluster_bootstrap_ci(diffs, seed=seed), signflip_pvalue(diffs, seed=seed))


def run_h1(records, refs, *, method: str = "agent", p0: float, seed: int = 0) -> HypothesisResult:
    """H1: средняя по кластерам доля успехов в moncayo выше p0 (p0 фиксируется после пилота)."""
    return _one_sample("H1", cluster_scores(records, refs, hypothesis="H1", method=method), p0, seed)


def run_h2(records, refs, *, method: str = "agent", p0: float, seed: int = 0) -> HypothesisResult:
    """H2: средняя по кластерам доля улучшений в corrected (цепи h2_selected) выше p0."""
    return _one_sample("H2", cluster_scores(records, refs, hypothesis="H2", method=method), p0, seed)


def run_h3(records, refs, *, baseline: str, method: str = "agent", seed: int = 0) -> dict:
    """H3: агент лучше выбранного на validation простого метода (тот же бюджет evaluate) и в
    воспроизведении, и в улучшении. Общий p-value это максимум двух (пересечение гипотез)."""
    rep = _paired("H3_reproduction",
                  cluster_scores(records, refs, hypothesis="H1", method=method),
                  cluster_scores(records, refs, hypothesis="H1", method=baseline), seed)
    imp = _paired("H3_improvement",
                  cluster_scores(records, refs, hypothesis="H2", method=method),
                  cluster_scores(records, refs, hypothesis="H2", method=baseline), seed)
    return {"reproduction": rep, "improvement": imp, "pvalue": max(rep.pvalue, imp.pvalue)}


def analyze(records: list[RunRecord], refs: dict[str, UnitReference], *, baseline: str,
            p0_h1: float, p0_h2: float, method: str = "agent", seed: int = 0, alpha: float = ALPHA) -> dict:
    """Все три подтверждающие гипотезы с поправкой Холма и описательные показатели."""
    h1 = run_h1(records, refs, method=method, p0=p0_h1, seed=seed)
    h2 = run_h2(records, refs, method=method, p0=p0_h2, seed=seed)
    h3 = run_h3(records, refs, baseline=baseline, method=method, seed=seed)
    reject = holm({"H1": h1.pvalue, "H2": h2.pvalue, "H3": h3["pvalue"]}, alpha)
    share = cluster_scores(records, refs, hypothesis="H2", method=method, share=True)
    return {
        "H1": h1, "H2": h2, "H3": h3, "reject": reject,
        "H2_share_mean": fmean(share.values()) if share else float("nan"),
        "parse_error_rate": parse_error_rate(records, method),
        "unfinished_rate": unfinished_rate(records, method),
        "alpha": alpha,
    }


# Публичные имена для отчёта (`analysis_report`): одновыборочный и парный критерии по кластерам.
one_sample_test = _one_sample
paired_test = _paired
