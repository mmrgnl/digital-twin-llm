"""Восстанавливает per-seed сводки этапа 2 из сохранённых прогнозов.

Новое обучение, солвер и модельная оценка test не выполняются. Исходные отчёты
остаются неизменными; результат записывается в results/track2/seed_results.json.
"""

import json

import numpy as np
import pandas as pd

from .gsm_data import DATA_DIR, RESULTS_DIR
from .metrics import evaluate_by_parent
from .track2 import digest, write_report

SEEDS = [0, 1, 2, 3, 4]


def _summary(values):
    return {
        "per_seed_macro_mae": [float(value) for value in values],
        "macro_mae": float(np.mean(values)),
        "macro_mae_sd": float(np.std(values)),
        "n_runs": len(values),
    }


def _check_summary(actual, saved, label):
    assert np.isclose(actual["macro_mae"], saved["macro_mae"]), label
    assert np.isclose(actual["macro_mae_sd"], saved["macro_mae_sd"]), label
    assert actual["n_runs"] == saved["n_runs"], label


def _per_seed(table, columns):
    return [
        evaluate_by_parent(table["parent_chain"], table["cost"], table[column])["macro_mae"]
        for column in columns
    ]


def main():
    processed = DATA_DIR / "processed"
    local = processed / "track2"
    index = pd.read_csv(processed / "dataset_index.csv", dtype={"parent_chain": str})
    dev = index[index["split"].ne("test")].set_index("instance_id", drop=False)
    test = index[index["split"].eq("test")].set_index("instance_id", drop=False)

    development = json.loads((RESULTS_DIR / "track2" / "development.json").read_text(
        encoding="utf-8"))
    third_path = RESULTS_DIR / "track3" / "development.json"
    third = json.loads(third_path.read_text(encoding="utf-8"))
    selected = next(row for row in development["finalists"]
                    if row["model"] == "lightgbm" and row["target"] == "residual")
    dev_selected = _summary(third["models"]["lightgbm"]["per_seed_macro_mae"])
    _check_summary(dev_selected, selected["oof"], "development selected")
    _check_summary(dev_selected, third["models"]["lightgbm"], "track3 selected")

    test2_path = RESULTS_DIR / "track2" / "test2_results.json"
    test2 = json.loads(test2_path.read_text(encoding="utf-8"))
    test2_predictions = pd.read_csv(local / "test2_predictions.csv",
                                    dtype={"parent_chain": str}).set_index("instance_id")
    assert test2_predictions.index.is_unique
    assert set(test2_predictions.index) == set(test.index)
    test2_predictions = test2_predictions.loc[test.index]
    assert test2_predictions["parent_chain"].eq(test["parent_chain"]).all()
    assert np.allclose(test2_predictions["cost"], test["cost"])
    test_selected = _summary(_per_seed(test2_predictions, [f"pred_s{s}" for s in SEEDS]))
    _check_summary(test_selected, test2["selected_ml"], "test2 selected")

    ablation_path = RESULTS_DIR / "track2" / "ablation_dev.json"
    ablation = json.loads(ablation_path.read_text(encoding="utf-8"))
    ablation_seeds = {}
    sources = {
        "track2/development.json": digest(RESULTS_DIR / "track2" / "development.json"),
        "track2/test2_results.json": digest(test2_path),
        "track2/test2_predictions.csv": digest(local / "test2_predictions.csv"),
        "track2/ablation_dev.json": digest(ablation_path),
        "track3/development.json": digest(third_path),
    }
    for tag in ("gin", "gin_no_edge"):
        original_path = processed / f"oof_{tag}.csv"
        crossed_path = local / f"ablation_{tag}_crossed.csv"
        original = pd.read_csv(original_path, dtype={"parent_chain": str}).set_index(
            "instance_id")
        crossed = pd.read_csv(crossed_path).set_index("instance_id")
        assert original.index.is_unique and crossed.index.is_unique
        assert set(original.index) == set(dev.index) == set(crossed.index)
        original = original.loc[dev.index]
        crossed = crossed.loc[dev.index]
        assert original["parent_chain"].eq(dev["parent_chain"]).all()
        assert np.allclose(original["cost"], dev["cost"])

        original_values = _per_seed(original, [f"y_pred_s{s}" for s in SEEDS])
        crossed_frame = dev[["parent_chain", "cost"]].copy()
        for seed in SEEDS:
            crossed_frame[f"pred_s{seed}"] = crossed[f"pred_s{seed}"].to_numpy()
        crossed_values = _per_seed(crossed_frame, [f"pred_s{s}" for s in SEEDS])
        edge_values, no_edge_values = (
            (original_values, crossed_values) if tag == "gin"
            else (crossed_values, original_values)
        )
        edges = _summary(edge_values)
        no_edges = _summary(no_edge_values)
        saved = ablation["comparisons"][tag]
        _check_summary(edges, saved["edges"], f"{tag} edges")
        _check_summary(no_edges, saved["no_edges"], f"{tag} no_edges")
        ablation_seeds[tag] = {"edges": edges, "no_edges": no_edges}
        sources[f"oof_{tag}.csv"] = digest(original_path)
        sources[f"ablation_{tag}_crossed.csv"] = digest(crossed_path)

    write_report("seed_results.json", {
        "note": "Только пересчёт сохранённых прогнозов; новое обучение и солвер не запускались.",
        "seeds": SEEDS,
        "development_selected": {
            "model": "lightgbm", "target": "residual", **dev_selected,
        },
        "test2_selected": {
            "model": "lightgbm", "target": "residual", **test_selected,
        },
        "ablations": ablation_seeds,
        "not_reconstructed": (
            "Поэкземплярные OOF-прогнозы трёх невыбранных development-финалистов "
            "не сохранены; их per-seed значения не восстанавливались новым обучением."
        ),
        "sources_sha256": sources,
    })
    print("Записан results/track2/seed_results.json; новые модели не обучались.")


if __name__ == "__main__":
    main()
