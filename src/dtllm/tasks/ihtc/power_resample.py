"""Мощность test C до предрегистрации: перевыборка задач из открытых прогонов (tune, validation).

    .venv/bin/python -m dtllm.tasks.ihtc.power_resample --runs pilot2_tune_C_2026-12-22 validation_C_2026-12-22

Критерии и поправка те же, что в `analysis_report`: знаково-перестановочный (для H1 и H2 точный, для H3
Монте-Карло), Холм внутри модели и по обеим моделям сразу. Модели берутся на одних и тех же задачах. Test не читает.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from functools import cache
from math import comb

import numpy as np

from dtllm.core.paths import DERIVED_DIR
from dtllm.tasks.gsm.analysis import holm

P0 = {"H1": 0.5, "H2": 0.2}


@cache
def share_pvalue(k: int, n: int, p0: float) -> float:
    """Точное p критерия для k успехов из n при разностях 1-p0 и -p0 (сумма по всем расстановкам знаков)."""
    obs, hits = k * (1 - p0) - (n - k) * p0, 0
    for i in range(k + 1):
        for j in range(n - k + 1):
            if (2 * i - k) * (1 - p0) + (2 * j - (n - k)) * p0 >= obs - 1e-9:
                hits += comb(k, i) * comb(n - k, j)
    return hits / 2 ** n


def load(run_ids: list[str], baseline: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Модели; массив [задача, модель+1] разрывов (последний столбец компаратор); признак трудной."""
    agent: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    base, hard = defaultdict(list), {}
    for run in run_ids:
        d = DERIVED_DIR / "experiments" / "ihtc" / run
        for line in (d / "records.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            hard[run, r["unit"]] = r["hard"]
            if r["valid"]:
                agent[run, r["unit"]][r["agent_model"]].append(r["s_gap"])
        for line in (d / "baseline_records.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["method"] == baseline:
                base[run, r["unit"]].append(r["s_gap"])
    models = sorted({m for v in agent.values() for m in v})
    units = [u for u in agent if all(m in agent[u] for m in models)]
    return models, np.array([[np.mean(agent[u][m]) for m in models] + [np.mean(base[u])] for u in units]), \
        np.array([hard[u] for u in units])


def power(gaps: np.ndarray, hard: np.ndarray, n: int, n_hard: int, sims: int, rng) -> np.ndarray:
    """[модель, гипотеза, правило]: доля подтверждений по Холму внутри модели и по правилу решения (оба Холма)."""
    k_models = gaps.shape[1] - 1
    signs = rng.choice([-1, 1], (4000, n))
    out = np.zeros((k_models, 3, 2))
    h_idx, e_idx = np.flatnonzero(hard), np.flatnonzero(~hard)
    for _ in range(sims):
        x = gaps[np.concatenate([rng.choice(h_idx, n_hard), rng.choice(e_idx, n - n_hard)])]
        ps = []
        for m in range(k_models):
            ok, d = x[:, m] <= 0.05, x[:, -1] - x[:, m]
            ps.append({"H1": share_pvalue(int(ok.sum()), n, P0["H1"]),
                       "H2": share_pvalue(int(ok[:n_hard].sum()), n_hard, P0["H2"]),
                       "H3": float((signs @ d >= d.sum() - 1e-9).mean())})
        overall = holm({(m, h): p for m, q in enumerate(ps) for h, p in q.items()})
        for m, q in enumerate(ps):
            inner = holm(q)
            for j, h in enumerate(("H1", "H2", "H3")):
                out[m, j] += inner[h], inner[h] and overall[m, h]
    return out / sims


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--baseline", default="random_greedy")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--n-hard", type=int, default=22)
    ap.add_argument("--sims", type=int, default=2000)
    args = ap.parse_args(argv)
    models, gaps, hard = load(args.runs, args.baseline)
    res = power(gaps, hard, args.n, args.n_hard, args.sims, np.random.default_rng(1))
    print(f"задач {len(hard)}, трудных {int(hard.sum())}; Холм внутри модели / правило решения (оба Холма)")
    for m, row in zip(models, res, strict=True):
        print(m, "  ".join(f"{h} {a:.2f}/{b:.2f}" for h, (a, b) in zip(("H1", "H2", "H3"), row, strict=True)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
