"""Единственный прогон на test по замороженным конфигурациям.

Читает results/frozen_configs.json (создаётся треками train_tabular и train_gin),
обучает каждую модель на всём development (train+validation) и оценивает на test.
Стохастические модели — seed-ы 0-4; детерминированные — один прогон с пояснением.

Выход:
  results/test_results.json          (в git: агрегаты по моделям и seed-ам)
  data/processed/test_predictions.csv (вне git: прогнозы по экземплярам)

Запускать ТОЛЬКО после заморозки конфигураций. Повторный запуск перезаписывает
те же файлы (конфигурации не меняются — нового подбора по test не происходит).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .gsm_data import DATA_DIR, RESULTS_DIR
from .metrics import evaluate_by_parent, log10_to_cost
from .train_tabular import load_data, make_model
from .train_gin import FoldData, load_graphs, predict, train_one


def main() -> int:
    frozen_path = RESULTS_DIR / "frozen_configs.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    assert "tabular" in frozen and "gin" in frozen, "сначала train_tabular и train_gin"
    seeds = frozen["tabular"]["seeds"]

    df, feature_cols = load_data()
    graphs = load_graphs()
    dev_mask = df["split"].isin(["train", "validation"])
    df_dev = df[dev_mask].copy()
    df_te = df[~dev_mask].copy()
    print(f"test: {len(df_te)} экземпляров, {df_te['parent_chain'].nunique()} родителей")

    preds = df_te[["instance_id", "parent_chain", "cost"]].copy()
    summary: dict[str, dict] = {}

    # --- табличные кандидаты ---
    from .train_tabular import feature_sets
    sets = feature_sets(feature_cols)
    for name, cand in frozen["tabular"]["candidates"].items():
        cols = sets[cand["feature_set"]]
        stochastic = cand["model"] in ("extratrees", "lightgbm")
        run_seeds = seeds if stochastic else [0]
        metrics = []
        for s in run_seeds:
            m = make_model(cand["model"], cand["config"], s)
            m.fit(df_dev[cols].to_numpy(), df_dev["log10_cost"].to_numpy())
            yp = log10_to_cost(m.predict(df_te[cols].to_numpy()))
            col = f"{name}#s{s}"
            preds[col] = yp
            metrics.append(evaluate_by_parent(df_te["parent_chain"].to_numpy(),
                                              df_te["cost"].to_numpy(), yp))
        summary[name] = _agg_runs(metrics, stochastic)

    # --- GIN и no-edge ---
    for tag in ("gin", "gin_no_edge"):
        cfg = frozen["gin"][tag]["config"]
        with_edges = tag == "gin"
        df_all = df.copy()
        metrics = []
        for s in seeds:
            fd = FoldData(df_all, graphs, dev_mask, with_edges)
            model = train_one(fd.tr, cfg, s)
            yp = fd.to_cost(predict(model, fd.va))
            col = f"{tag}#s{s}"
            preds[col] = yp
            metrics.append(evaluate_by_parent(fd.va_meta["parent_chain"].to_numpy(),
                                              fd.va_meta["cost"].to_numpy(), yp))
        summary[tag] = _agg_runs(metrics, True)

    preds.to_csv(DATA_DIR / "processed" / "test_predictions.csv", index=False)
    out = {"evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "frozen_sha256": __import__("hashlib").sha256(
               frozen_path.read_bytes()).hexdigest(),
           "models": summary}
    (RESULTS_DIR / "test_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    print("\nитоги test (макро-MAE, среднее +- SD по seed-ам):")
    for name, s in sorted(summary.items(), key=lambda kv: kv[1]["macro_mae_mean"]):
        print(f"  {name}: {s['macro_mae_mean']:.1f} +- {s['macro_mae_sd']:.1f} "
              f"(pooled {s['pooled_mae_mean']:.1f}, macro-MAPE {s['macro_mape_mean']:.2f}%)")
    return 0


def _agg_runs(metrics: list[dict], stochastic: bool) -> dict:
    def m(key):
        vals = [x[key] for x in metrics]
        return float(np.mean(vals)), float(np.std(vals))
    mm, ms = m("macro_mae")
    pm, _ = m("pooled_mae")
    mp, _ = m("macro_mape")
    pp, _ = m("pooled_mape")
    return {"macro_mae_mean": mm, "macro_mae_sd": ms, "pooled_mae_mean": pm,
            "macro_mape_mean": mp, "pooled_mape_mean": pp,
            "n_runs": len(metrics), "stochastic": stochastic,
            "per_run_macro_mae": [x["macro_mae"] for x in metrics]}


if __name__ == "__main__":
    sys.exit(main())
