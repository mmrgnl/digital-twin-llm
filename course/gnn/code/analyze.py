"""Анализ гипотез H1/H2 и обязательный разбор примера и ошибки.

H1: (а) GIN против лучших табличных моделей (практическое сравнение);
    (б) GIN против заново обученной GIN без рёбер (вклад связей) —
    парные по seed-ам разности макро-MAE на test.

H2: delta_i = MAPE_i(no-edge) - MAPE_i(gin) в п.п. для каждого родителя test;
    основной контраст — среднее delta в группе high branching против low.
    На test это наблюдение, согласующееся/не согласующееся с H2.
    Development OOF-вариант — диагностика (folds использовались для настройки).

Выход: results/analysis.json и results/analysis.md.

Запуск: .venv\\Scripts\\python.exe -m course.gnn.code.analyze
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .gsm_data import DATA_DIR, RESULTS_DIR
from .metrics import mae, mape

SEEDS = [0, 1, 2, 3, 4]
BRANCH_GROUPS = {"low": "<0.2", "mid": "0.2-0.4", "high": ">0.4"}


def branch_group(b: float) -> str:
    if b < 0.2:
        return "low"
    if b <= 0.4:
        return "mid"
    return "high"


def _per_parent_mape(df: pd.DataFrame, pred_col: str) -> pd.Series:
    return df.groupby("parent_chain").apply(
        lambda g: mape(g["cost"].to_numpy(), g[pred_col].to_numpy()),
        include_groups=False)


def h2_table(preds: pd.DataFrame, parent_groups: dict[str, str],
             seeds: list[int]) -> pd.DataFrame:
    """delta_i = MAPE(no-edge) - MAPE(gin), усреднённая по seed-ам."""
    deltas = []
    for s in seeds:
        g = _per_parent_mape(preds, f"gin#s{s}")
        n = _per_parent_mape(preds, f"gin_no_edge#s{s}")
        deltas.append((n - g).rename(f"s{s}"))
    d = pd.concat(deltas, axis=1)
    out = pd.DataFrame({"parent_chain": d.index,
                        "delta_mape_mean": d.mean(axis=1).to_numpy(),
                        "delta_mape_sd": d.std(axis=1).to_numpy()})
    out["branch_group"] = out["parent_chain"].map(parent_groups)
    return out


def main() -> int:
    test_res = json.loads((RESULTS_DIR / "test_results.json").read_text(encoding="utf-8"))
    frozen = json.loads((RESULTS_DIR / "frozen_configs.json").read_text(encoding="utf-8"))
    split_doc = json.loads((RESULTS_DIR / "split.json").read_text(encoding="utf-8"))
    parent_groups = {p: branch_group(v["branching"])
                     for p, v in split_doc["parent_structure"].items()}
    parent_struct = split_doc["parent_structure"]

    preds = pd.read_csv(DATA_DIR / "processed" / "test_predictions.csv",
                        dtype={"parent_chain": str})
    models = test_res["models"]
    lines: list[str] = []

    # ---------- H1 ----------
    gin = models["gin"]
    no_edge = models["gin_no_edge"]
    tab_names = [k for k in models if k not in ("gin", "gin_no_edge")]
    tab_best_name = frozen["tabular"]["tabular_best"]
    lgbm_best_name = frozen["tabular"]["lightgbm_best"]
    tab_test_oracle_name = min(tab_names, key=lambda k: models[k]["macro_mae_mean"])
    lgbm_names = [k for k in tab_names if k.startswith("lightgbm")]
    lgbm_test_oracle_name = min(lgbm_names, key=lambda k: models[k]["macro_mae_mean"])

    paired = [n - g for n, g in zip(no_edge["per_run_macro_mae"], gin["per_run_macro_mae"])]
    h1 = {
        "gin": gin, "gin_no_edge": no_edge,
        "tabular_best_name": tab_best_name, "tabular_best": models[tab_best_name],
        "lightgbm_best_name": lgbm_best_name, "lightgbm_best": models[lgbm_best_name],
        "tabular_test_oracle_name": tab_test_oracle_name,
        "tabular_test_oracle": models[tab_test_oracle_name],
        "lightgbm_test_oracle_name": lgbm_test_oracle_name,
        "lightgbm_test_oracle": models[lgbm_test_oracle_name],
        "edges_gain_paired_macro_mae": {
            "per_seed": paired, "mean": float(np.mean(paired)), "sd": float(np.std(paired))},
    }
    lines += ["# Анализ H1/H2", "",
              "## H1: вклад рёбер и сравнение с табличными моделями", "",
              f"- GIN: макро-MAE {gin['macro_mae_mean']:.1f} ± {gin['macro_mae_sd']:.1f}",
              f"- GIN без рёбер: {no_edge['macro_mae_mean']:.1f} ± {no_edge['macro_mae_sd']:.1f}",
              f"- LightGBM, выбранный на development ({lgbm_best_name}): "
              f"{models[lgbm_best_name]['macro_mae_mean']:.1f}",
              f"- Tabular, выбранный на development ({tab_best_name}): "
              f"{models[tab_best_name]['macro_mae_mean']:.1f}",
              f"- LightGBM test-oracle, post-hoc ({lgbm_test_oracle_name}): "
              f"{models[lgbm_test_oracle_name]['macro_mae_mean']:.1f}",
              f"- Tabular test-oracle, post-hoc ({tab_test_oracle_name}): "
              f"{models[tab_test_oracle_name]['macro_mae_mean']:.1f}",
              "- У GIN и no-edge различаются hidden/dropout/epochs: разность не изолирует рёбра.",
              f"- Парный по seed-ам выигрыш рёбер (no-edge − GIN): "
              f"{np.mean(paired):.1f} ± {np.std(paired):.1f} (per-seed: "
              + ", ".join(f"{p:.1f}" for p in paired) + ")", ""]

    # ---------- H2 на test ----------
    h2t = h2_table(preds, parent_groups, SEEDS)
    group_means = h2t.groupby("branch_group")["delta_mape_mean"].agg(["mean", "count"])
    h2_test = {"per_parent": h2t.to_dict("records"),
               "group_means": group_means["mean"].to_dict(),
               "group_counts": group_means["count"].to_dict()}
    contrast = (group_means["mean"].get("high", np.nan), group_means["mean"].get("low", np.nan))
    consistent = bool(contrast[0] > contrast[1]) if not np.isnan(contrast).any() else None
    h2_test["high_vs_low_consistent"] = consistent
    lines += ["## H2: выигрыш рёбер по группам разветвлённости (test)", "",
              "| группа | родителей | средний ΔMAPE (no-edge − GIN), п.п. |", "|---|---|---|"]
    for g in ("low", "mid", "high"):
        if g in group_means.index:
            lines.append(f"| {g} ({BRANCH_GROUPS[g]}) | {int(group_means['count'][g])} | "
                         f"{group_means['mean'][g]:.2f} |")
    lines += ["", f"Контраст high>low: **{'согласуется' if consistent else 'не согласуется'} с H2** "
              "Группы малы, а конфигурации GIN/no-edge различаются: зависимость от "
              "разветвлённости надёжно не оценена.", ""]

    # ---------- график H2 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    colors = {"low": "#4878cf", "mid": "#b8860b", "high": "#d65f5f"}
    x = [parent_struct[p]["branching"] for p in h2t["parent_chain"]]
    sizes = [max(20.0, parent_struct[p]["n_stages"] ** 0.5) for p in h2t["parent_chain"]]
    for g in ("low", "mid", "high"):
        sub = h2t[h2t["branch_group"] == g]
        xs = [parent_struct[p]["branching"] for p in sub["parent_chain"]]
        ss = [max(20.0, parent_struct[p]["n_stages"] ** 0.5) for p in sub["parent_chain"]]
        ax.scatter(xs, sub["delta_mape_mean"], s=ss, color=colors[g],
                   label=f"{g} ({BRANCH_GROUPS[g]}), n={len(sub)}", alpha=0.85)
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("branching родителя: доля стадий с out-degree > 1")
    ax.set_ylabel("ΔMAPE (no-edge − GIN), п.п.")
    ax.set_title("H2: выигрыш рёбер против разветвлённости (test; размер точки = √n_stages)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "h2_delta_test.png", dpi=140)
    plt.close(fig)

    # ---------- H2 диагностика на development OOF ----------
    h2_dev = None
    oof_g = DATA_DIR / "processed" / "oof_gin.csv"
    oof_n = DATA_DIR / "processed" / "oof_gin_no_edge.csv"
    if oof_g.exists() and oof_n.exists():
        og = pd.read_csv(oof_g, dtype={"parent_chain": str})
        on = pd.read_csv(oof_n, dtype={"parent_chain": str})
        dev = og[["instance_id", "parent_chain", "cost"]].copy()
        for s in SEEDS:
            dev[f"gin#s{s}"] = og[f"y_pred_s{s}"]
            dev[f"gin_no_edge#s{s}"] = on[f"y_pred_s{s}"]
        h2d = h2_table(dev, parent_groups, SEEDS)
        gm = h2d.groupby("branch_group")["delta_mape_mean"].agg(["mean", "count"])
        h2_dev = {"per_parent": h2d.to_dict("records"), "group_means": gm["mean"].to_dict(),
                  "group_counts": gm["count"].to_dict()}
        lines += ["### Диагностика на development OOF (folds участвовали в настройке)", ""]
        for g in ("low", "mid", "high"):
            if g in gm.index:
                lines.append(f"- {g}: средний ΔMAPE {gm['mean'][g]:.2f} п.п. (родителей {int(gm['count'][g])})")
        lines.append("")

    # ---------- пример и ошибка ----------
    key_models = [f"gin#s{s}" for s in SEEDS] + [f"{tab_best_name}#s{s}" for s in (SEEDS if models[tab_best_name]["stochastic"] else [0])]
    ex = preds.copy()
    ex["pred_gin"] = ex[[c for c in ex.columns if c.startswith("gin#")]].mean(axis=1)
    tab_cols = [c for c in ex.columns if c.startswith(f"{tab_best_name}#")]
    ex["pred_tab"] = ex[tab_cols].mean(axis=1)
    ex["rel_err_gin"] = (ex["pred_gin"] - ex["cost"]).abs() / ex["cost"]
    ex["rel_err_tab"] = (ex["pred_tab"] - ex["cost"]).abs() / ex["cost"]

    # пример: экземпляр, ближайший к медиане относительной ошибки GIN (типичный)
    med = ex["rel_err_gin"].median()
    example = ex.iloc[(ex["rel_err_gin"] - med).abs().argsort().iloc[0]]
    # ошибка: максимальная относительная ошибка GIN
    worst = ex.loc[ex["rel_err_gin"].idxmax()]
    def inst_info(row):
        p = row["parent_chain"]
        return {"instance_id": row["instance_id"], "parent_chain": p,
                "cost": float(row["cost"]), "pred_gin": float(row["pred_gin"]),
                "pred_tabular_best": float(row["pred_tab"]),
                "rel_err_gin": float(row["rel_err_gin"]),
                "rel_err_tab": float(row["rel_err_tab"]),
                "n_stages": parent_struct[p]["n_stages"],
                "branching": parent_struct[p]["branching"],
                "branch_group": parent_groups[p]}
    example_info, worst_info = inst_info(example), inst_info(worst)
    lines += ["## Пример прогноза и характерная ошибка", "",
              f"Типичный пример (медианная ошибка GIN): `{example_info['instance_id']}` "
              f"(родитель {example_info['parent_chain']}, стадий {example_info['n_stages']}, "
              f"branching {example_info['branching']:.3f}): факт {example_info['cost']:.0f}, "
              f"GIN {example_info['pred_gin']:.0f}, {tab_best_name} {example_info['pred_tabular_best']:.0f}.",
              "",
              f"Характерная ошибка (макс. относительная у GIN): `{worst_info['instance_id']}` "
              f"(родитель {worst_info['parent_chain']}, стадий {worst_info['n_stages']}, "
              f"branching {worst_info['branching']:.3f}): факт {worst_info['cost']:.0f}, "
              f"GIN {worst_info['pred_gin']:.0f} ({worst_info['rel_err_gin']*100:.1f}%), "
              f"{tab_best_name} {worst_info['pred_tabular_best']:.0f} ({worst_info['rel_err_tab']*100:.1f}%)."]

    # ---------- разбивка ошибок: тип экземпляра и размер ----------
    index = pd.read_csv(DATA_DIR / "processed" / "dataset_index.csv",
                        dtype={"parent_chain": str})
    ex2 = ex.merge(index[["instance_id", "kind", "n_stages"]], on="instance_id",
                   how="left", suffixes=("", "_idx"))
    breakdown: dict = {}
    for col, name in (("kind", "по типу экземпляра"),):
        grp = ex2.groupby(col)[["rel_err_gin", "rel_err_tab"]].mean() * 100
        breakdown[name] = grp.round(2).to_dict(orient="index")
    med_size = ex2["n_stages"].median()
    ex2["size_group"] = np.where(ex2["n_stages"] > med_size, "крупные", "небольшие")
    grp = ex2.groupby("size_group")[["rel_err_gin", "rel_err_tab"]].mean() * 100
    breakdown["по размеру сети"] = grp.round(2).to_dict(orient="index")
    lines += ["## Разбивка ошибок", ""]
    for name, b in breakdown.items():
        lines.append(f"{name}: " + "; ".join(
            f"{k}: GIN {v['rel_err_gin']:.1f}%, {tab_best_name} {v['rel_err_tab']:.1f}%"
            for k, v in b.items()))
    lines.append("")

    analysis = {"h1": h1, "h2_test": h2_test, "h2_dev_diagnostic": h2_dev,
                "example": example_info, "worst_error": worst_info,
                "error_breakdown": breakdown}
    (RESULTS_DIR / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    (RESULTS_DIR / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
