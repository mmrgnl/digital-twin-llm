"""Графовый трек курсового проекта: GIN с рёбрами и без рёбер.

GIN получает те же сырые поля вершин (7 полей + индикатор пропуска), что и
табличный трек, плюс направленные рёбра (source -> target). Вариант no-edge —
та же архитектура с пустым списком рёбер, обучается заново (контроль H1).

Пулинг: concat(global_mean_pool, global_max_pool); цель: log10(cost),
стандартизованная по train-части fold-а; признаки вершин стандартизуются по
вершинам train-части fold-а (без утечки). Отчётные ошибки — в исходных единицах.

Протокол совпадает с табличным треком: отбор по 5 dev folds (seed 0, макро-MAE),
OOF и validation-контроль с seed-ами 0-4, заморозка конфигураций для test.

Перед обучением — sanity-проверки: направление рёбер, изоляция графов в батче,
работа без рёбер.

Запуск: .venv\\Scripts\\python.exe -m course.gnn.code.train_gin [--max-epochs N]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_max_pool, global_mean_pool

from .gsm_data import DATA_DIR, RESULTS_DIR
from .metrics import evaluate_by_parent, log10_to_cost

SEEDS = [0, 1, 2, 3, 4]
DEVICE = torch.device("cpu")  # графы крошечные; CPU воспроизводимее (см. README)

GIN_GRID = [
    {"hidden": h, "layers": L, "dropout": d, "lr": 1e-3, "epochs": e, "batch": 16}
    for h in (32, 64) for L in (2, 3) for d in (0.0, 0.3) for e in (150, 300)
]


class GINRegressor(nn.Module):
    """GIN -> concat(mean, max) pooling -> [+ log10(n_stages)] -> MLP.

    Sum-pooling не используется: на графах в тысячи вершин сумма взрывает
    вход головы (проверено дымовым тестом). log10(n_stages) — разрешённый
    неструктурный признак, тем самым доступный и табличным моделям.
    """

    def __init__(self, in_dim: int, hidden: int, layers: int, dropout: float,
                 global_dim: int = 1):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        dim = in_dim
        for _ in range(layers):
            mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                nn.Linear(hidden, hidden))
            self.convs.append(GINConv(mlp, train_eps=True))
            # LayerNorm по признакам каждой вершины: BatchNorm ломался на
            # хабах сотен рёбер (running stats не видели таких масштабов).
            self.norms.append(nn.LayerNorm(hidden))
            dim = hidden
        self.dropout = dropout
        self.head = nn.Sequential(nn.Linear(2 * hidden + global_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1))

    def forward(self, x, edge_index, batch, gf):
        h = x
        for conv, norm in zip(self.convs, self.norms):
            h = conv(h, edge_index)
            h = norm(h)
            h = torch.relu(h)
            h = torch.dropout(h, self.dropout, self.training)
        hg = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch), gf],
                       dim=1)
        return self.head(hg).squeeze(-1)


# ---------------- sanity-проверки ----------------

def run_sanity_checks() -> None:
    torch.manual_seed(0)
    # 1. Направление рёбер: информация идёт source -> target, а не наоборот.
    conv = GINConv(nn.Sequential(nn.Linear(1, 4), nn.ReLU(), nn.Linear(4, 4)),
                   train_eps=False)
    with torch.no_grad():  # детерминированные веса
        for p in conv.parameters():
            p.fill_(1.0)
    x = torch.tensor([[1.0], [0.0]])
    ei_fwd = torch.tensor([[0], [1]])      # a -> b
    out = conv(x, ei_fwd)
    # у b (target) появился вклад от a; у a вклада от b быть не должно
    assert torch.allclose(out[0], conv(x, torch.empty((2, 0), dtype=torch.long))[0]), \
        "направление: на a повлияло ребро, хотя оно входящее"
    assert not torch.allclose(out[1], conv(x, torch.empty((2, 0), dtype=torch.long))[1]), \
        "направление: b не получило сообщение от a"
    # 2. Изоляция графов в батче.
    g1 = Data(x=torch.tensor([[1.0], [2.0]]),
              edge_index=torch.tensor([[0], [1]]))
    g2 = Data(x=torch.tensor([[5.0], [6.0], [7.0]]),
              edge_index=torch.tensor([[0, 1], [1, 2]]))
    loader = DataLoader([g1, g2], batch_size=2)
    batch = next(iter(loader))
    h_batched = conv(batch.x, batch.edge_index)[:2]
    h_alone = conv(g1.x, g1.edge_index)
    assert torch.allclose(h_batched, h_alone), "батч склеил разные графы"
    # 3. Пустой список рёбер работает.
    h = conv(x, torch.empty((2, 0), dtype=torch.long))
    assert h.shape == (2, 4)
    print("sanity-проверки GIN пройдены: направление, изоляция батча, no-edge")


# ---------------- данные ----------------

def load_graphs() -> dict[str, Data]:
    return torch.load(DATA_DIR / "processed" / "graphs.pt", weights_only=False)


def standardizer(graphs: list[Data]) -> tuple[torch.Tensor, torch.Tensor]:
    X = torch.cat([g.x for g in graphs], dim=0)
    mu = X.mean(dim=0)
    sd = X.std(dim=0)
    sd[sd < 1e-8] = 1.0
    return mu, sd


def apply_std(g: Data, mu, sd, y_mu: float, y_sd: float, with_edges: bool,
              gf_mu: float, gf_sd: float) -> Data:
    gf = (torch.log10(torch.tensor([float(g.x.shape[0])])) - gf_mu) / gf_sd
    out = Data(x=(g.x - mu) / sd,
               edge_index=g.edge_index if with_edges else torch.empty((2, 0), dtype=torch.long),
               y=(torch.log10(g.y) - y_mu) / y_sd,
               gf=gf.reshape(1, 1))
    return out


def train_one(graphs: list[Data], cfg: dict, seed: int) -> GINRegressor:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GINRegressor(in_dim=graphs[0].x.shape[1], hidden=cfg["hidden"],
                         layers=cfg["layers"], dropout=cfg["dropout"],
                         global_dim=graphs[0].gf.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    lossf = nn.MSELoss()
    loader = DataLoader(graphs, batch_size=cfg["batch"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(cfg["epochs"]):
        for batch in loader:
            opt.zero_grad()
            pred = model(batch.x, batch.edge_index, batch.batch, batch.gf)
            loss = lossf(pred, batch.y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model: GINRegressor, graphs: list[Data]) -> np.ndarray:
    loader = DataLoader(graphs, batch_size=64, shuffle=False)
    preds = []
    for batch in loader:
        preds.append(model(batch.x, batch.edge_index, batch.batch, batch.gf))
    return torch.cat(preds).numpy()


class FoldData:
    """Подготовка данных fold-а: стандартизация только по train-части."""

    def __init__(self, df: pd.DataFrame, graphs: dict[str, Data],
                 tr_mask: pd.Series, with_edges: bool):
        tr_ids = df.loc[tr_mask, "instance_id"].tolist()
        va_ids = df.loc[~tr_mask, "instance_id"].tolist()
        y_tr = df.loc[tr_mask, "log10_cost"].to_numpy()
        y_mu, y_sd = float(y_tr.mean()), float(y_tr.std() + 1e-8)
        mu, sd = standardizer([graphs[i] for i in tr_ids])
        n_tr = np.log10([graphs[i].x.shape[0] for i in tr_ids])
        gf_mu, gf_sd = float(n_tr.mean()), float(n_tr.std() + 1e-8)
        self.tr = [apply_std(graphs[i], mu, sd, y_mu, y_sd, with_edges, gf_mu, gf_sd)
                   for i in tr_ids]
        self.va = [apply_std(graphs[i], mu, sd, y_mu, y_sd, with_edges, gf_mu, gf_sd)
                   for i in va_ids]
        self.y_mu, self.y_sd = y_mu, y_sd
        self.va_meta = df.loc[~tr_mask, ["instance_id", "parent_chain", "cost"]]

    def to_cost(self, z: np.ndarray) -> np.ndarray:
        return log10_to_cost(z * self.y_sd + self.y_mu)


def cv_score(df_dev: pd.DataFrame, graphs: dict[str, Data], cfg: dict,
             with_edges: bool, seed: int) -> float:
    fold_maes = []
    for f in sorted(df_dev["dev_fold"].unique()):
        fd = FoldData(df_dev, graphs, df_dev["dev_fold"] != f, with_edges)
        model = train_one(fd.tr, cfg, seed)
        pred = fd.to_cost(predict(model, fd.va))
        res = evaluate_by_parent(fd.va_meta["parent_chain"].to_numpy(),
                                 fd.va_meta["cost"].to_numpy(), pred)
        fold_maes.append(res["macro_mae"])
    return float(np.mean(fold_maes))


def main() -> int:
    run_sanity_checks()
    index = pd.read_csv(DATA_DIR / "processed" / "dataset_index.csv",
                        dtype={"parent_chain": str})
    graphs = load_graphs()
    df_dev = index[index["split"].isin(["train", "validation"])].copy()
    df_tr = index[index["split"] == "train"].copy()
    df_va = index[index["split"] == "validation"].copy()
    print(f"development: {len(df_dev)} экземпляров, {df_dev['parent_chain'].nunique()} родителей")

    selection: list[dict] = []
    best: dict[bool, dict] = {}
    for with_edges in (True, False):
        tag = "gin" if with_edges else "gin_no_edge"
        for cfg in GIN_GRID:
            score = cv_score(df_dev, graphs, cfg, with_edges, seed=0)
            selection.append({"variant": tag, "config": cfg, "cv_macro_mae": score})
            if with_edges not in best or score < best[with_edges]["cv_macro_mae"]:
                best[with_edges] = {"variant": tag, "config": cfg, "cv_macro_mae": score}
            print(f"  {tag} {cfg}: cv_macro_mae={score:.1f}", flush=True)

    print("\nлучшие конфигурации:")
    for k, v in best.items():
        print(f"  {v['variant']}: {v['config']} cv_macro_mae={v['cv_macro_mae']:.1f}")

    dev_report: dict[str, dict] = {}
    for with_edges in (True, False):
        v = best[with_edges]
        tag = v["variant"]
        oof_metrics, val_metrics = [], []
        oof_all = None
        for seed in SEEDS:
            # OOF на development
            parts = []
            for f in sorted(df_dev["dev_fold"].unique()):
                fd = FoldData(df_dev, graphs, df_dev["dev_fold"] != f, with_edges)
                model = train_one(fd.tr, v["config"], seed)
                part = fd.va_meta.copy()
                part["y_pred"] = fd.to_cost(predict(model, fd.va))
                parts.append(part)
            oof = pd.concat(parts)
            if oof_all is None:
                oof_all = oof.rename(columns={"y_pred": f"y_pred_s{seed}"})
            else:
                oof_all[f"y_pred_s{seed}"] = oof["y_pred"].to_numpy()
            oof_metrics.append(evaluate_by_parent(
                oof["parent_chain"].to_numpy(), oof["cost"].to_numpy(),
                oof["y_pred"].to_numpy()))
            # контроль на фиксированной validation-части
            fd = FoldData(pd.concat([df_tr, df_va]), graphs,
                          pd.concat([df_tr, df_va])["split"] == "train", with_edges)
            model = train_one(fd.tr, v["config"], seed)
            pred = fd.to_cost(predict(model, fd.va))
            val_metrics.append(evaluate_by_parent(
                fd.va_meta["parent_chain"].to_numpy(), fd.va_meta["cost"].to_numpy(), pred))
        def agg(ms):
            return {"macro_mae_mean": float(np.mean([x["macro_mae"] for x in ms])),
                    "macro_mae_sd": float(np.std([x["macro_mae"] for x in ms])),
                    "pooled_mae_mean": float(np.mean([x["pooled_mae"] for x in ms])),
                    "macro_mape_mean": float(np.mean([x["macro_mape"] for x in ms]))}
        dev_report[tag] = {"oof": agg(oof_metrics), "validation": agg(val_metrics)}
        oof_all.to_csv(DATA_DIR / "processed" / f"oof_{tag}.csv", index=False)
        print(f"{tag}: OOF macro-MAE {dev_report[tag]['oof']['macro_mae_mean']:.1f}"
              f" +- {dev_report[tag]['oof']['macro_mae_sd']:.1f}; "
              f"val macro-MAE {dev_report[tag]['validation']['macro_mae_mean']:.1f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "gin_selection.json").write_text(
        json.dumps({"selection_runs": selection, "best": list(best.values())},
                   ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (RESULTS_DIR / "gin_dev.json").write_text(
        json.dumps(dev_report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    frozen_path = RESULTS_DIR / "frozen_configs.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8")) if frozen_path.exists() else {}
    frozen["gin"] = {v["variant"]: {"config": v["config"]} for v in best.values()}
    frozen["gin"]["seeds"] = SEEDS
    frozen["gin"]["target"] = "log10_cost"
    frozen_path.write_text(json.dumps(frozen, ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8")
    print("записано: gin_selection.json, gin_dev.json, frozen_configs.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
