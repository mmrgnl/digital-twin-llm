"""Табличный трек курсового проекта.

Модели: константа, Ridge, ExtraTrees, LightGBM. Наборы признаков: Core / Full
(без структуры графа). Цель обучения: log10(cost); отчётные ошибки — в исходных
единицах после обратного преобразования.

Протокол:
- подбор гиперпараметров: 5 заранее зафиксированных групповых folds внутри
  development (train+validation), метрика отбора — средний по folds макро-MAE,
  seed 0;
- выбранные конфигурации: OOF-оценка на development с seed-ами 0-4 (среднее +- SD);
- контроль на фиксированной validation-части: обучение только на train, seed-ы 0-4;
- итог: results/tabular_selection.json, results/tabular_dev.json,
  results/frozen_configs.json (секция tabular) для единственного прогона на test.

Запуск: .venv\\Scripts\\python.exe -m course.gnn.code.train_tabular
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .gsm_data import DATA_DIR, RESULTS_DIR, core_feature_names, full_feature_names
from .metrics import evaluate_by_parent, log10_to_cost, mae

SEEDS = [0, 1, 2, 3, 4]

RIDGE_GRID = [{"alpha": a} for a in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)]
ET_GRID = [
    {"max_depth": d, "min_samples_leaf": l, "max_features": f}
    for d in (None, 12) for l in (1, 3) for f in ("sqrt", 0.7)
]
# Примечание к сетке (зафиксировано на этапе development, до test):
# min_child_samples=20 при малых обучающих folds вырождается в константу
# (LightGBM не может разбить лист) — такие конфигурации заменены на 2 и 10.
LGBM_GRID = [
    {"learning_rate": lr, "num_leaves": nl, "min_child_samples": mc,
     "n_estimators": ne, "feature_fraction": 0.8}
    for lr in (0.05, 0.1) for nl in (15, 31) for mc in (2, 10) for ne in (500, 1500)
]


def make_model(name: str, cfg: dict, seed: int):
    if name == "constant":
        return DummyRegressor(strategy="mean")
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(**cfg))
    if name == "extratrees":
        return ExtraTreesRegressor(n_estimators=400, n_jobs=4, random_state=seed, **cfg)
    if name == "lightgbm":
        return lgb.LGBMRegressor(objective="regression", verbosity=-1, num_threads=4,
                                 seed=seed, subsample_seed=seed,
                                 feature_fraction_seed=seed, **cfg)
    raise ValueError(name)


def load_data() -> tuple[pd.DataFrame, list[str]]:
    """Мета-колонки индекса + табличные признаки. Возвращает (df, feature_cols).

    Структурные колонки индекса (n_edges, branching, степени и т.п.) в df не
    попадают: они не признаки моделей (см. field_dictionary).
    """
    index = pd.read_csv(DATA_DIR / "processed" / "dataset_index.csv",
                        dtype={"parent_chain": str})
    feats = pd.read_csv(DATA_DIR / "processed" / "features_tabular.csv",
                        dtype={"instance_id": str}).set_index("instance_id")
    meta = index[["instance_id", "parent_chain", "kind", "split", "dev_fold",
                  "cost", "log10_cost"]].copy()
    df = meta.merge(feats, left_on="instance_id", right_index=True, how="left")
    return df, list(feats.columns)


def feature_sets(feature_cols: list[str]) -> dict[str, list[str]]:
    sample = {c: 0.0 for c in feature_cols}
    return {"core": core_feature_names(sample), "full": full_feature_names(sample)}


def cv_macro_mae(df_dev: pd.DataFrame, cols: list[str], model_name: str,
                 cfg: dict, seed: int) -> float:
    """Средний по dev folds макро-MAE (в исходных единицах)."""
    fold_maes = []
    for f in sorted(df_dev["dev_fold"].unique()):
        tr = df_dev[df_dev["dev_fold"] != f]
        va = df_dev[df_dev["dev_fold"] == f]
        m = make_model(model_name, cfg, seed)
        m.fit(tr[cols].to_numpy(), tr["log10_cost"].to_numpy())
        pred = log10_to_cost(m.predict(va[cols].to_numpy()))
        res = evaluate_by_parent(va["parent_chain"].to_numpy(),
                                 va["cost"].to_numpy(), pred)
        fold_maes.append(res["macro_mae"])
    return float(np.mean(fold_maes))


def oof_predictions(df_dev: pd.DataFrame, cols: list[str], model_name: str,
                    cfg: dict, seed: int) -> pd.DataFrame:
    """Out-of-fold прогнозы на development (исходные единицы)."""
    out = []
    for f in sorted(df_dev["dev_fold"].unique()):
        tr = df_dev[df_dev["dev_fold"] != f]
        va = df_dev[df_dev["dev_fold"] == f]
        m = make_model(model_name, cfg, seed)
        m.fit(tr[cols].to_numpy(), tr["log10_cost"].to_numpy())
        part = va[["instance_id", "parent_chain", "cost"]].copy()
        part["y_pred"] = log10_to_cost(m.predict(va[cols].to_numpy()))
        out.append(part)
    return pd.concat(out)


def main() -> int:
    df, feature_cols = load_data()
    sets = feature_sets(feature_cols)
    df_dev = df[df["split"].isin(["train", "validation"])].copy()
    df_tr = df[df["split"] == "train"].copy()
    df_va = df[df["split"] == "validation"].copy()
    print(f"development: {len(df_dev)} экземпляров, {df_dev['parent_chain'].nunique()} родителей "
          f"(train {df_tr['parent_chain'].nunique()}, val {df_va['parent_chain'].nunique()})")

    grids = {"constant": [{}], "ridge": RIDGE_GRID, "extratrees": ET_GRID,
             "lightgbm": LGBM_GRID}
    selection: list[dict] = []
    best: dict[tuple[str, str], dict] = {}
    for set_name, cols in sets.items():
        for model_name, grid in grids.items():
            for cfg in grid:
                score = cv_macro_mae(df_dev, cols, model_name, cfg, seed=0)
                selection.append({"feature_set": set_name, "model": model_name,
                                  "config": cfg, "cv_macro_mae": score})
                key = (set_name, model_name)
                if key not in best or score < best[key]["cv_macro_mae"]:
                    best[key] = {"feature_set": set_name, "model": model_name,
                                 "config": cfg, "cv_macro_mae": score}
                print(f"  {set_name}/{model_name} {cfg}: cv_macro_mae={score:.1f}", flush=True)

    # Итоговые кандидаты: лучший LightGBM и лучший табличный вообще (+ константа и Ridge для отчёта).
    lgbm_best = min((v for v in best.values() if v["model"] == "lightgbm"),
                    key=lambda v: v["cv_macro_mae"])
    tabular_best = min(best.values(), key=lambda v: v["cv_macro_mae"])
    candidates = {f"{v['model']}[{v['feature_set']}]": v
                  for v in best.values()}
    print("\nлучшие по (набор, модель):")
    for k, v in sorted(candidates.items(), key=lambda kv: kv[1]["cv_macro_mae"]):
        print(f"  {k}: cv_macro_mae={v['cv_macro_mae']:.1f} cfg={v['config']}")
    print(f"\nLightGBM-best: {lgbm_best['feature_set']}/{lgbm_best['config']}")
    print(f"Tabular-best: {tabular_best['model']}[{tabular_best['feature_set']}] {tabular_best['config']}")

    # OOF и validation-оценка выбранных конфигураций с seed-ами 0-4.
    dev_report: dict[str, dict] = {}
    for name, v in candidates.items():
        cols = sets[v["feature_set"]]
        oof_metrics, val_metrics = [], []
        oof_all = None
        for seed in SEEDS:
            stochastic = v["model"] in ("extratrees", "lightgbm")
            s = seed if stochastic else 0
            oof = oof_predictions(df_dev, cols, v["model"], v["config"], s)
            if oof_all is None:
                oof_all = oof.rename(columns={"y_pred": f"y_pred_s{s}"})
            else:
                oof_all[f"y_pred_s{s}"] = oof["y_pred"].to_numpy()
            oof_metrics.append(evaluate_by_parent(
                oof["parent_chain"].to_numpy(), oof["cost"].to_numpy(),
                oof["y_pred"].to_numpy()))
            # контроль на фиксированной validation-части
            m = make_model(v["model"], v["config"], s)
            m.fit(df_tr[cols].to_numpy(), df_tr["log10_cost"].to_numpy())
            pred = log10_to_cost(m.predict(df_va[cols].to_numpy()))
            val_metrics.append(evaluate_by_parent(
                df_va["parent_chain"].to_numpy(), df_va["cost"].to_numpy(), pred))
            if not stochastic:
                break
        def agg(ms):
            return {"macro_mae_mean": float(np.mean([x["macro_mae"] for x in ms])),
                    "macro_mae_sd": float(np.std([x["macro_mae"] for x in ms])),
                    "pooled_mae_mean": float(np.mean([x["pooled_mae"] for x in ms])),
                    "macro_mape_mean": float(np.mean([x["macro_mape"] for x in ms]))}
        dev_report[name] = {"oof": agg(oof_metrics), "validation": agg(val_metrics)}
        oof_all.to_csv(DATA_DIR / "processed" / f"oof_{name.replace('[', '_').replace(']', '')}.csv",
                       index=False)
        print(f"{name}: OOF macro-MAE {dev_report[name]['oof']['macro_mae_mean']:.1f}"
              f" +- {dev_report[name]['oof']['macro_mae_sd']:.1f}; "
              f"val macro-MAE {dev_report[name]['validation']['macro_mae_mean']:.1f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "tabular_selection.json").write_text(
        json.dumps({"selection_runs": selection,
                    "best_per_pair": [v for v in best.values()],
                    "lightgbm_best": lgbm_best, "tabular_best": tabular_best},
                   ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (RESULTS_DIR / "tabular_dev.json").write_text(
        json.dumps(dev_report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    frozen_path = RESULTS_DIR / "frozen_configs.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8")) if frozen_path.exists() else {}
    frozen["tabular"] = {
        "candidates": {k: {"feature_set": v["feature_set"], "model": v["model"],
                           "config": v["config"]} for k, v in candidates.items()},
        "lightgbm_best": f"{lgbm_best['model']}[{lgbm_best['feature_set']}]",
        "tabular_best": f"{tabular_best['model']}[{tabular_best['feature_set']}]",
        "seeds": SEEDS,
        "target": "log10_cost",
    }
    frozen_path.write_text(json.dumps(frozen, ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8")
    print(f"\nзаписано: tabular_selection.json, tabular_dev.json, frozen_configs.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
