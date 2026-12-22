"""Метрики курсового проекта.

Основная: макро-MAE — MAE в исходных единицах стоимости внутри каждой
родительской сети, затем среднее по родителям с равным весом.
Дополнительно: pooled MAE (по всем экземплярам), MAPE и макро-MAPE.
Обучение ведётся на log10(cost); все отчётные ошибки — после обратного
преобразования в исходные единицы.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE в процентах."""
    y_true = np.asarray(y_true, dtype=np.float64)
    return float(np.mean(np.abs(y_true - y_pred) / y_true) * 100.0)


def evaluate_by_parent(parents: np.ndarray, y_true: np.ndarray,
                       y_pred: np.ndarray) -> dict:
    """Все метрики отчёта. parents — родительская сеть каждого экземпляра."""
    df = pd.DataFrame({"parent": parents, "y_true": y_true, "y_pred": y_pred})
    per_parent = (
        df.groupby("parent")
        .apply(lambda g: pd.Series({
            "mae": mae(g["y_true"].to_numpy(), g["y_pred"].to_numpy()),
            "mape": mape(g["y_true"].to_numpy(), g["y_pred"].to_numpy()),
            "n": len(g),
        }), include_groups=False)
        .reset_index()
    )
    return {
        "macro_mae": float(per_parent["mae"].mean()),
        "pooled_mae": mae(df["y_true"].to_numpy(), df["y_pred"].to_numpy()),
        "pooled_mape": mape(df["y_true"].to_numpy(), df["y_pred"].to_numpy()),
        "macro_mape": float(per_parent["mape"].mean()),
        "n_instances": int(len(df)),
        "n_parents": int(per_parent.shape[0]),
        "per_parent": per_parent,
    }


def log10_to_cost(z: np.ndarray) -> np.ndarray:
    return np.power(10.0, z)
