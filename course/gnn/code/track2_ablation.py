"""Парная абляция на development с признаками и конфигами этапа 1."""

import json

import numpy as np
import pandas as pd

from .gsm_data import DATA_DIR, RESULTS_DIR
from .track2 import (LOCAL, digest, paired, parent_errors, score, seed_summary,
                     write_report)
from .train_gin import FoldData, load_graphs, predict, run_sanity_checks, train_one


def main():
    frozen_path = RESULTS_DIR / "frozen_configs.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))["gin"]
    processed = DATA_DIR / "processed"
    index = pd.read_csv(processed / "dataset_index.csv", dtype={"parent_chain": str})
    dev = index[index["split"].isin(["train", "validation"])].copy()
    graphs = load_graphs()
    run_sanity_checks()
    LOCAL.mkdir(parents=True, exist_ok=True)
    report = {}
    source_hashes = {}
    for tag in ("gin", "gin_no_edge"):
        config = frozen[tag]["config"]
        reuse_path = processed / f"oof_{tag}.csv"
        reused = pd.read_csv(reuse_path, dtype={"parent_chain": str})
        if not reused["instance_id"].is_unique or set(reused["instance_id"]) != set(dev["instance_id"]):
            raise ValueError(f"{tag}: прогнозы этапа 1 относятся к другой выборке")
        reused = reused.set_index("instance_id").loc[dev["instance_id"]]
        if (not reused["parent_chain"].eq(dev["parent_chain"].to_numpy()).all()
                or not np.allclose(reused["cost"], dev["cost"], rtol=1e-12)):
            raise ValueError(f"{tag}: метаданные сохранённых прогнозов не совпадают")
        source_hashes[reuse_path.name] = digest(reuse_path)
        original_has_edges = tag == "gin"
        reused_scores, new_scores = [], []
        output = dev[["instance_id"]].copy()
        folds = [FoldData(dev, graphs, dev["dev_fold"] != fold, not original_has_edges)
                 for fold in sorted(dev["dev_fold"].unique())]
        for seed in frozen["seeds"]:
            previous = reused[f"y_pred_s{seed}"].to_numpy()
            parts = []
            for fold in folds:
                model = train_one(fold.tr, config, seed)
                parts.append(pd.Series(fold.to_cost(predict(model, fold.va)), index=fold.va_meta.index))
            fresh = pd.concat(parts).reindex(dev.index).to_numpy()
            output[f"pred_s{seed}"] = fresh
            reused_scores.append(score(dev, previous))
            new_scores.append(score(dev, fresh))
            print(f"{tag}: парный seed {seed} готов", flush=True)
        edges, no_edges = (reused_scores, new_scores) if original_has_edges else (new_scores, reused_scores)
        report[tag] = {
            "config": config, "original_variant_reused": "edges" if original_has_edges else "no_edges",
            "edges": seed_summary(edges), "no_edges": seed_summary(no_edges),
            "gain_from_edges": paired(parent_errors(no_edges), parent_errors(edges)),
            "per_seed_gain": [n["macro_mae"] - e["macro_mae"] for e, n in zip(edges, no_edges)],
        }
        output.to_csv(LOCAL / f"ablation_{tag}_crossed.csv", index=False)
    write_report("ablation_dev.json", {
        "note": "OOF-диагностика на фолдах подбора. Входы этапа 1, без start_cost.",
        "n_instances": len(dev), "n_parents": int(dev["parent_chain"].nunique()),
        "seeds": frozen["seeds"], "frozen_sha256": digest(frozen_path),
        "graphs_sha256": digest(processed / "graphs.pt"), "reused_oof_sha256": source_hashes,
        "comparisons": report,
    })


if __name__ == "__main__":
    main()
