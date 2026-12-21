"""Простые методы B: правила приоритета, случайные приоритеты, локальный спуск, отжиг (бюджет K оценок)."""

from .budgeted import BudgetedEvaluator, BudgetExhausted, MethodResult
from .params import METHOD_NAMES, PARAMS, STOCHASTIC, MethodParams
from .registry import make_params, run_method

__all__ = ["BudgetedEvaluator", "BudgetExhausted", "MethodResult", "METHOD_NAMES", "PARAMS", "STOCHASTIC",
           "MethodParams", "make_params", "run_method"]
