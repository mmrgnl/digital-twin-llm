"""Диагностика на development: рёбра в GIN и статистики графа в LightGBM."""

import json

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from dtllm.tasks.gsm.canon.load import load_chain_file
from dtllm.tasks.gsm.model.derived import topological_order

from .build_features import resolve_canon
from .gsm_data import DATA_DIR, RESULTS_DIR
from .metrics import log10_to_cost
from .track2 import (digest, inputs, oof, paired, parent_errors, score, seed_summary,
                     start_data)
from .train_gin import load_graphs, predict, run_sanity_checks, standardizer, train_one

OUT = RESULTS_DIR / "track3"
MODES = ("no_edges", "forward", "bidirectional")


def graph_inputs(dev, graphs, train_mask, mode):
    """Нормировка признаков и поправки только по обучающим графам."""
    global_features = torch.tensor(
        dev[["n_stages", "log10_start_cost"]].to_numpy(), dtype=torch.float32)
    global_features[:, 0].log10_()
    target = torch.tensor(
        (dev["log10_cost"] - dev["log10_start_cost"]).to_numpy(), dtype=torch.float32)
    train = torch.tensor(train_mask.to_numpy())
    target_mean = target[train].mean()
    target_scale = target[train].std(unbiased=False).clamp_min(1e-8)
    global_train = global_features[train]
    global_features = (
        (global_features - global_train.mean(dim=0))
        / global_train.std(dim=0, unbiased=False).clamp_min(1e-8)
    )
    node_mean, node_scale = standardizer([graphs[i] for i in dev.loc[train_mask, "instance_id"]])
    samples = []
    for pos, instance_id in enumerate(dev["instance_id"]):
        graph = graphs[instance_id]
        edges = graph.edge_index
        if mode == "no_edges":
            edges = edges[:, :0]
        elif mode == "bidirectional":
            edges = torch.cat((edges, edges.flip(0)), dim=1)
        samples.append(Data(
            x=(graph.x - node_mean) / node_scale,
            edge_index=edges,
            gf=global_features[pos:pos + 1],
            y=((target[pos] - target_mean) / target_scale).reshape(1),
        ))
    return samples, float(target_mean), float(target_scale)


def gin_oof(dev, graphs, config, seeds, mode):
    predictions = np.full((len(seeds), len(dev)), np.nan)
    for fold in sorted(dev["dev_fold"].unique()):
        train_mask = dev["dev_fold"].ne(fold)
        samples, mean, scale = graph_inputs(dev, graphs, train_mask, mode)
        train = [samples[i] for i in np.flatnonzero(train_mask)]
        valid = [samples[i] for i in np.flatnonzero(~train_mask)]
        start = dev.loc[~train_mask, "start_cost"].to_numpy()
        log_start = dev.loc[~train_mask, "log10_start_cost"].to_numpy()
        for row, seed in enumerate(seeds):
            model = train_one(train, config, seed)
            correction = predict(model, valid) * scale + mean
            predictions[row, ~train_mask] = np.minimum(log10_to_cost(log_start + correction), start)
        print(f"GIN {mode}: фолд {fold} готов", flush=True)
    if not np.isfinite(predictions).all():
        raise ValueError(f"{mode}: неполные или нечисловые OOF-прогнозы")
    return [score(dev, pred) for pred in predictions]


def topology_columns(dev):
    names = ["branching", "mean_out_degree", "longest_path", "sink_share"]
    rows = []
    for canon_file in dev["canon_file"]:
        chain = load_chain_file(resolve_canon(canon_file))
        depth = {}
        out_degree = []
        for stage in topological_order(chain):
            depth[stage] = max((depth[parent] + 1 for parent in chain.predecessors(stage)), default=0)
            out_degree.append(len(chain.successors(stage)))
        degrees = np.asarray(out_degree)
        rows.append((np.mean(degrees > 1), degrees.mean(), max(depth.values()), np.mean(degrees == 0)))
    dev[names] = pd.DataFrame(rows, columns=names, index=dev.index)
    return names


def main():
    torch.set_num_threads(2)
    run_sanity_checks()
    frozen_path = RESULTS_DIR / "frozen_configs.json"
    decision_path = RESULTS_DIR / "track2" / "selection_decision.json"
    config = json.loads(frozen_path.read_text(encoding="utf-8"))["gin"]["gin"]["config"]
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    source_hashes = inputs()
    if source_hashes != decision["inputs_sha256"]:
        raise ValueError("Разбиение, конфигурации или таблицы отличаются от этапа 2")
    dev, columns = start_data(test=False)
    if columns != decision["columns"] or set(dev["split"]) != {"train", "validation"}:
        raise ValueError("Ожидались исходные признаки этапа 2 и только development")
    if (dev["dev_fold"].isna().any() or dev["dev_fold"].nunique() != 5
            or dev.groupby("parent_chain")["dev_fold"].nunique().gt(1).any()):
        raise ValueError("Нарушена группировка пяти development-фолдов")
    seeds = decision["seeds"]
    graphs = load_graphs()
    graphs = {i: graphs[i] for i in dev["instance_id"]}
    metrics = {mode: gin_oof(dev, graphs, config, seeds, mode) for mode in MODES}
    print("LightGBM: сравнение с четырьмя статистиками графа", flush=True)
    structure = topology_columns(dev)
    candidate = decision["best_ml"]
    metrics["lightgbm"] = [oof(dev, columns, candidate, seed) for seed in seeds]
    metrics["lightgbm_structure"] = [oof(dev, columns + structure, candidate, seed) for seed in seeds]
    errors = {name: parent_errors(values) for name, values in metrics.items()}
    comparisons = (
        ("no_edges", "forward"),
        ("forward", "bidirectional"),
        ("no_edges", "bidirectional"),
        ("lightgbm", "bidirectional"),
        ("lightgbm", "lightgbm_structure"),
    )
    report = {
        "note": "Разведочный OOF на development, фолды использовались на предыдущих этапах.",
        "n_instances": len(dev),
        "n_parents": int(dev["parent_chain"].nunique()),
        "seeds": seeds,
        "target": "log10(optimum / start_cost)",
        "gin_config": config,
        "lightgbm_config": candidate["config"],
        "structure_columns": structure,
        "inputs_sha256": source_hashes | {
            "graphs.pt": digest(DATA_DIR / "processed" / "graphs.pt"),
            "selection_decision.json": digest(decision_path),
        },
        "models": {name: seed_summary(values) for name, values in metrics.items()},
        "comparisons": {
            f"{before}_vs_{after}": paired(errors[before], errors[after])
            for before, after in comparisons
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    temp = OUT / "development.tmp"
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(OUT / "development.json")


if __name__ == "__main__":
    main()
