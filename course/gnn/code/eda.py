"""EDA курсового проекта — ТОЛЬКО по development (train+validation).

Строит таблицы и графики в results/figures/ (png, коммитятся) и печатает
сводки. Сырые таблицы Willems не выводятся — только агрегаты.

Запуск: .venv\\Scripts\\python.exe -m course.gnn.code.eda
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .gsm_data import DATA_DIR, RESULTS_DIR

FIG_DIR = RESULTS_DIR / "figures"


def main() -> int:
    index = pd.read_csv(DATA_DIR / "processed" / "dataset_index.csv",
                        dtype={"parent_chain": str})
    feats = pd.read_csv(DATA_DIR / "processed" / "features_tabular.csv",
                        dtype={"instance_id": str}).set_index("instance_id")
    dev = index[index["split"].isin(["train", "validation"])].copy()
    df = dev.merge(feats, left_on="instance_id", right_index=True, how="left",
                   suffixes=("", "_f"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out: dict = {}

    # 1. Состав датасета
    comp_kind = index.groupby(["split", "kind"]).size().unstack(fill_value=0)
    comp_dev = dev.groupby("kind").size().to_dict()
    out["composition_by_split"] = comp_kind.to_dict()
    out["development"] = {"instances": len(dev), "parents": int(dev["parent_chain"].nunique()),
                          "by_kind": comp_dev}
    print("== Состав development ==")
    print(comp_kind)
    print(f"development: {len(dev)} экземпляров, {dev['parent_chain'].nunique()} родителей")

    # 2. Распределение стоимости (лог-шкала)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].hist(np.log10(dev["cost"]), bins=20, color="#4878cf")
    ax[0].set_xlabel("log10(стоимость)")
    ax[0].set_ylabel("число экземпляров")
    ax[0].set_title("Распределение стоимости (development)")
    ax[1].hist(dev["log10_cost"], bins=20, color="#6acc65")
    ax[1].set_xlabel("log10(стоимость)")
    ax[1].set_title("Цель обучения: log10(cost)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_cost_dist.png", dpi=140)
    plt.close(fig)
    out["cost"] = {"min": float(dev["cost"].min()), "max": float(dev["cost"].max()),
                   "median": float(dev["cost"].median())}
    print(f"стоимость: {dev['cost'].min():.0f} .. {dev['cost'].max():.0f} "
          f"(медиана {dev['cost'].median():.0f}) — {np.log10(dev['cost'].max()/dev['cost'].min()):.1f} порядков")

    # 3. Разброс стоимости внутри родителя (оригинал vs копии)
    spread = (dev.groupby("parent_chain")["cost"]
              .agg(lambda s: s.max() / s.min() if len(s) > 1 else 1.0)
              .sort_values(ascending=False))
    out["within_parent_spread_top5"] = spread.head(5).to_dict()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.bar(range(len(spread)), spread.to_numpy(), color="#d65f5f")
    ax.set_xticks(range(len(spread)))
    ax.set_xticklabels(spread.index, rotation=90, fontsize=7)
    ax.set_xlabel("родительская сеть")
    ax.set_ylabel("max/min стоимости копий")
    ax.set_title("Разброс стоимости внутри копий одного родителя (development)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_within_parent.png", dpi=140)
    plt.close(fig)
    print(f"разброс внутри родителя: медиана {spread.median():.2f}x, макс {spread.max():.2f}x")

    # 4. Стоимость против ключевых признаков
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    for a, col, lab in zip(ax, ("n_stages", "stage_cost_sum", "avg_demand_sum"),
                           ("число стадий", "Σ stage_cost", "Σ avg_demand")):
        a.scatter(df[col], df["cost"], s=14, alpha=0.7)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel(lab)
        a.set_ylabel("стоимость")
        r = np.corrcoef(np.log10(df[col].clip(lower=1e-9)), df["log10_cost"])[0, 1]
        a.set_title(f"r(log)={r:.2f}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_cost_vs_features.png", dpi=140)
    plt.close(fig)

    # 5. Карта размера и разветвлённости (все 38 родителей — структура не метка)
    split_doc = json.loads((RESULTS_DIR / "split.json").read_text(encoding="utf-8"))
    ps = pd.DataFrame(split_doc["parent_structure"]).T
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    colors = {"train": "#4878cf", "validation": "#6acc65", "test": "#d65f5f"}
    for part, sub in ps.groupby(ps.index.map(split_doc["assignment"])):
        ax.scatter(sub["n_stages"], sub["branching"], s=26, label=part,
                   color=colors[part], alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlabel("число стадий (лог)")
    ax.set_ylabel("branching: доля стадий с out-degree > 1")
    ax.axhline(0.2, color="grey", lw=0.8, ls="--")
    ax.axhline(0.4, color="grey", lw=0.8, ls="--")
    ax.legend(title="split")
    ax.set_title("38 родительских сетей: размер, разветвлённость, split")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_structure_map.png", dpi=140)
    plt.close(fig)

    # 6. Пропуски
    miss = df[[c for c in feats.columns]].isna().mean()
    miss = miss[miss > 0]
    out["missing"] = miss.to_dict()
    print("пропуски в признаках:", miss.to_dict() if len(miss) else "нет")
    n_std_missing = float((feats["stage_time_std_missing_share"] > 0).mean())
    print(f"доля экземпляров с пропусками stage_time_std: {n_std_missing:.2f}")

    (RESULTS_DIR / "eda_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"\nграфики -> {FIG_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
