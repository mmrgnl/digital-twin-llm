"""Стоимость допустимого плана, табличная поправка и отдельная оценка test-2."""

import argparse
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from dtllm.tasks.gsm.baselines import common_start
from dtllm.tasks.gsm.canon.load import load_chain_file
from dtllm.tasks.gsm.model.evaluate import evaluate

from .build_features import resolve_canon
from .gsm_data import DATA_DIR, RESULTS_DIR
from .metrics import evaluate_by_parent, log10_to_cost
from .train_tabular import ET_GRID, LGBM_GRID, SEEDS, feature_sets, load_data, make_model

OUT = RESULTS_DIR / "track2"
PROCESSED = DATA_DIR / "processed"
LOCAL = PROCESSED / "track2"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_report(name, report):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def inputs():
    return {path.name: digest(path) for path in (
        PROCESSED / "dataset_index.csv", PROCESSED / "features_tabular.csv",
        RESULTS_DIR / "split.json", RESULTS_DIR / "frozen_configs.json",
    )}


def start_data(test):
    table, columns = load_data()
    index = pd.read_csv(PROCESSED / "dataset_index.csv", usecols=["instance_id", "canon_file"])
    table = table[table["split"].eq("test").eq(test)].merge(
        index, on="instance_id", validate="one_to_one")
    costs = []
    for row in table.itertuples():
        chain = load_chain_file(resolve_canon(row.canon_file))
        result = evaluate(chain, common_start(chain, "corrected"), "corrected")
        if not result.feasible or not np.isfinite(result.cost) or result.cost <= 0:
            raise ValueError(f"{row.instance_id}: недопустимая стоимость простого плана")
        if result.cost < row.cost and not np.isclose(result.cost, row.cost, rtol=1e-8, atol=1e-6):
            raise ValueError(f"{row.instance_id}: стоимость плана ниже доказанного оптимума")
        costs.append(result.cost)
    table["start_cost"] = costs
    table["log10_start_cost"] = np.log10(costs)
    return table, feature_sets(columns)["full"] + ["log10_start_cost"]


def predict_cost(train, target, columns, candidate, seed):
    model = make_model(candidate["model"], candidate["config"], seed)
    y = train["log10_cost"].to_numpy()
    if candidate["target"] == "residual":
        y = y - train["log10_start_cost"].to_numpy()
    model.fit(train[columns].to_numpy(), y)
    pred = model.predict(target[columns].to_numpy())
    if candidate["target"] == "residual":
        pred = pred + target["log10_start_cost"].to_numpy()
    if not np.isfinite(pred).all():
        raise ValueError("Нечисловой прогноз")
    return np.minimum(log10_to_cost(pred), target["start_cost"].to_numpy())


def score(table, prediction):
    return evaluate_by_parent(table["parent_chain"], table["cost"], prediction)


def summary(metrics):
    return {
        key: float(np.mean([m[key] for m in metrics]))
        for key in ("macro_mae", "macro_mape", "pooled_mae", "pooled_mape")
    } | {"macro_mae_sd": float(np.std([m["macro_mae"] for m in metrics])),
         "n_runs": len(metrics)}


def seed_summary(metrics):
    """Агрегаты и обязательные результаты каждого запуска по seed-ам."""
    return summary(metrics) | {
        "per_seed_macro_mae": [float(m["macro_mae"]) for m in metrics],
    }


def paired(before, after):
    gains = (before - after).sort_index()
    if not np.isfinite(gains).all() or len(gains) < 2:
        raise ValueError("Неполное парное сравнение")
    return {
        "mean": float(gains.mean()),
        "median": float(gains.median()),
        "wins": int((gains > 0).sum()),
        "parents": len(gains),
        "leave_one_out_min": float(((gains.sum() - gains) / (len(gains) - 1)).min()),
        "per_parent": gains.to_dict(),
    }


def parent_errors(metrics):
    return pd.concat([m["per_parent"].set_index("parent")["mae"] for m in metrics],
                     axis=1).mean(axis=1)


def oof(dev, columns, candidate, seed):
    parts = []
    for fold in sorted(dev["dev_fold"].unique()):
        valid = dev["dev_fold"].eq(fold)
        parts.append(pd.Series(predict_cost(dev[~valid], dev[valid], columns, candidate, seed),
                               index=dev[valid].index))
    return score(dev, pd.concat(parts).reindex(dev.index).to_numpy())


def develop():
    if (OUT / "test2_results.json").exists():
        raise FileExistsError("Test-2 уже зафиксирован; решение об отборе нельзя перезаписать")
    dev, columns = start_data(test=False)
    LOCAL.mkdir(parents=True, exist_ok=True)
    dev[["instance_id", "start_cost"]].to_csv(LOCAL / "start_cost_dev.csv", index=False)
    start = score(dev, dev["start_cost"])
    by_split = {name: summary([score(part, part["start_cost"])])
                for name, part in dev.groupby("split")}
    runs = []
    for model, grid in (("extratrees", ET_GRID), ("lightgbm", LGBM_GRID)):
        for target in ("direct", "residual"):
            for config in grid:
                candidate = {"model": model, "target": target, "config": config}
                value = oof(dev, columns, candidate, seed=0)["macro_mae"]
                runs.append(candidate | {"seed0_oof_macro_mae": value})
            print(f"{model}/{target}: проверено {len(grid)} настроек", flush=True)

    finalists = []
    for model in ("extratrees", "lightgbm"):
        for target in ("direct", "residual"):
            group = [r for r in runs if (r["model"], r["target"]) == (model, target)]
            candidate = min(group, key=lambda r: r["seed0_oof_macro_mae"])
            metrics = [oof(dev, columns, candidate, seed) for seed in SEEDS]
            finalists.append(candidate | {
                "oof": seed_summary(metrics),
                "gain_vs_start": paired(parent_errors([start]), parent_errors(metrics)),
            })
    best = min(finalists, key=lambda r: r["oof"]["macro_mae"])
    gain = best["gain_vs_start"]
    promote = gain["mean"] > 0 and gain["median"] > 0 and gain["leave_one_out_min"] > 0
    write_report("development.json", {
        "n_instances": len(dev), "n_parents": start["n_parents"],
        "start_only": summary([start]), "start_only_by_split": by_split,
        "median_optimum_over_start": float((dev["cost"] / dev["start_cost"]).median()),
        "selection_runs": runs, "finalists": finalists,
    })
    write_report("selection_decision.json", {
        "selected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs_sha256": inputs(), "seeds": SEEDS, "columns": columns,
        "rule": "Лучший по OOF макро-MAE; поправка проходит только при положительных "
                "среднем, медиане и минимуме среднего выигрыша после удаления одного родителя.",
        "best_ml": best, "selected": best["model"] if promote else "start_only",
    })
    print(f"Простой план: {start['macro_mae']:.0f}; лучший ML: "
          f"{best['oof']['macro_mae']:.0f}; выбран {'ML' if promote else 'простой план'}",
          flush=True)


def test2():
    report_path = OUT / "test2_results.json"
    if report_path.exists():
        raise FileExistsError("Test-2 уже зафиксирован")
    decision_path = OUT / "selection_decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if decision["inputs_sha256"] != inputs():
        raise ValueError("Входные артефакты изменились после выбора модели")
    dev, columns = start_data(test=False)
    if columns != decision["columns"]:
        raise ValueError("Набор признаков изменился")
    test, _ = start_data(test=True)
    predictions = test[["instance_id", "parent_chain", "cost", "start_cost"]].copy()
    start = score(test, test["start_cost"])
    report = {
        "note": "Вторая оценка ранее просмотренного test; выбор по development.",
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "decision_sha256": digest(decision_path),
        "n_instances": len(test), "n_parents": start["n_parents"],
        "selected": decision["selected"], "start_only": summary([start]),
    }
    if decision["selected"] != "start_only":
        candidate = decision["best_ml"]
        metrics = []
        for seed in decision["seeds"]:
            pred = predict_cost(dev, test, columns, candidate, seed)
            predictions[f"pred_s{seed}"] = pred
            metrics.append(score(test, pred))
        report["selected_ml"] = seed_summary(metrics)
        report["gain_vs_start"] = paired(parent_errors([start]), parent_errors(metrics))
    LOCAL.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(LOCAL / "test2_predictions.csv", index=False)
    write_report("test2_results.json", report)
    print(f"Test-2: {len(test)} экземпляров; простой план {start['macro_mae']:.0f}; "
          f"выбран {decision['selected']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("development", "test2"))
    args = parser.parse_args()
    {"development": develop, "test2": test2}[args.step]()
