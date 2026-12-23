"""Сборка признаков курсового проекта из dataset_index.csv.

Выход (вне git):
  data/processed/features_tabular.csv  — табличные признаки (без структуры)
  data/processed/graphs.pt             — список torch_geometric Data для GIN

Табличные признаки: агрегаты разрешённых сырых полей стадий (см. gsm_data).
Признаки вершин GIN: те же сырые поля (7 полей + индикатор пропуска
stage_time_std); рёбра направленные (source -> target), только для GIN с рёбрами.

Запуск: .venv\\Scripts\\python.exe -m course.gnn.code.build_features
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .gsm_data import (DATA_DIR, PACKAGE_DIR, REPO_ROOT, load_canon, node_features,
                       tabular_features)

INDEX_PATH = DATA_DIR / "processed" / "dataset_index.csv"
OUT_TABULAR = DATA_DIR / "processed" / "features_tabular.csv"
OUT_GRAPHS = DATA_DIR / "processed" / "graphs.pt"


def resolve_canon(canon_file: str) -> Path:
    p = Path(canon_file)
    if p.is_absolute():
        return p
    p = REPO_ROOT / canon_file
    if p.exists():
        return p
    # каноны копий лежат в пакете: derived/... -> data/package/derived/...
    return PACKAGE_DIR / canon_file


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-graphs", action="store_true")
    args = ap.parse_args()

    index = pd.read_csv(INDEX_PATH, dtype={"parent_chain": str})
    rows = []
    graphs = []  # (instance_id, Data)
    torch = None
    if not args.skip_graphs:
        import torch as _torch
        from torch_geometric.data import Data
        torch = _torch

    for rec in index.itertuples(index=False):
        canon_path = resolve_canon(rec.canon_file)
        chain, stages, arcs = load_canon(canon_path)
        feats = tabular_features(stages)
        feats["instance_id"] = rec.instance_id
        rows.append(feats)
        if torch is not None:
            X = node_features(stages)
            ids = [s.id for s in chain.stages]
            pos = {s: i for i, s in enumerate(ids)}
            ei = np.array([[pos[a] for a, _ in arcs], [pos[b] for _, b in arcs]],
                          dtype=np.int64) if arcs else np.zeros((2, 0), dtype=np.int64)
            data = Data(x=torch.tensor(X, dtype=torch.float32),
                        edge_index=torch.tensor(ei, dtype=torch.long),
                        y=torch.tensor([float(rec.cost)], dtype=torch.float32))
            graphs.append((rec.instance_id, data))

    df = pd.DataFrame(rows).set_index("instance_id")
    df.to_csv(OUT_TABULAR)
    print(f"табличные признаки: {df.shape[0]} x {df.shape[1]} -> {OUT_TABULAR}")
    if torch is not None:
        torch.save(dict(graphs), OUT_GRAPHS)
        print(f"графы: {len(graphs)} -> {OUT_GRAPHS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
