"""Мощность повтора test C (волна v2, 60 задач) перевыборкой задач test C-v1. Печатает только агрегаты.

    .venv/bin/python -m dtllm.tasks.ihtc.power_wave_v2 [число трудных, по умолчанию 32]

Читает закрытые записи test C-v1, агенту недоступен. Способ: `docs/preregistration_C_v2.md`, раздел 3.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from dtllm.tasks.gsm.analysis import holm
from dtllm.tasks.ihtc.paths import closed_dir_c
from dtllm.tasks.ihtc.power_resample import P0

N, SIMS = 60, 4000


def load(d: Path):
    agent, base, hard = defaultdict(lambda: defaultdict(list)), defaultdict(list), {}
    succ = defaultdict(lambda: defaultdict(list))
    for line in (d / "records.jsonl").read_text().splitlines():
        r = json.loads(line)
        hard[r["unit"]] = r["hard"]
        if r["valid"]:
            agent[r["unit"]][r["agent_model"]].append(r["s_gap"])
            succ[r["unit"]][r["agent_model"]].append(r["s_h1_success"])
    for line in (d / "baseline_records.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["method"] == "random_greedy":
            base[r["unit"]].append(r["s_gap"])
    models = ["sonnet", "haiku"]
    units = list(hard)
    assert len(units) == 40 and all(agent[u][m] for u in units for m in models)
    G = np.array([[np.mean(agent[u][m]) for m in models] + [np.mean(base[u])] for u in units])
    H = np.array([hard[u] for u in units])
    S = np.array([[np.mean(succ[u][m]) for m in models] for u in units])
    h_idx, e_idx = np.flatnonzero(H), np.flatnonzero(~H)
    return G, S, H, h_idx, e_idx, models


def run(G, S, h_idx, e_idx, models, n, n_hard, shrink):
    rng = np.random.default_rng(1)
    signs = rng.choice([-1, 1], (4000, n))
    D = G[:, 2:] - G[:, :2]
    mix = (n_hard * D[h_idx].mean(0) + (n - n_hard) * D[e_idx].mean(0)) / n   # ожидаемая разность
    hits = defaultdict(float)
    for _ in range(SIMS):
        idx = np.concatenate([rng.choice(h_idx, n_hard), rng.choice(e_idx, n - n_hard)])
        p = {}
        for m, name in enumerate(models):
            diff = D[idx, m] - shrink * mix[m]
            for h, part in (("H1", idx), ("H2", idx[:n_hard])):
                s = S[part, m] - P0[h]
                p[name, h] = float((signs[:, :len(s)] @ s >= s.sum() - 1e-9).mean())
            p[name, "H3"] = float((signs @ diff >= diff.sum() - 1e-9).mean())
        main = p.pop(("sonnet", "H3"))
        hits["sonnet", "H3"] += main <= 0.025
        for key, rej in holm(p).items():
            hits[key] += rej
    return {f"{m} {h}": round(v / SIMS, 2) for (m, h), v in sorted(hits.items())}


def main() -> int:
    n_hard = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    G, S, H, h_idx, e_idx, models = load(closed_dir_c() / "runs" / "test_C_v1")
    print("доли успехов C-v1: sonnet %.3f / %.3f, haiku %.3f / %.3f" % (S[:,0].mean(), S[H,0].mean(), S[:,1].mean(), S[H,1].mean()))
    print("наблюдённая разность H3 (п.п.): sonnet %.1f, haiku %.1f" % tuple(100 * (G[:, 2] - G[:, m]).mean() for m in (0, 1)))
    for label, n, nh, s in (("эффект как в C-v1", N, n_hard, 0.0), ("эффект H3 вдвое меньше", N, n_hard, 0.5),
                            ("эффект H3 0,65 от C-v1", N, n_hard, 0.35), ("как в C-v1, трудных 55% (как в v1)", N, 33, 0.0)):
        print(label, f"n={n} трудных={nh}", run(G, S, h_idx, e_idx, models, n, nh, s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
