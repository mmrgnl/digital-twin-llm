"""Простые методы поиска без LLM (этап 6а): единый интерфейс с бюджетом K, ремонт допустимости."""

from .budgeted import BudgetedEvaluator, BudgetExhausted, MethodResult
from .params import METHOD_NAMES, PARAMS, PRIVILEGED, STOCHASTIC, MethodParams
from .registry import make_params, run_method
from .structure import Structure, repair, structure

__all__ = [
    "BudgetedEvaluator", "BudgetExhausted", "MethodResult", "METHOD_NAMES", "PARAMS", "PRIVILEGED",
    "STOCHASTIC", "MethodParams", "make_params", "run_method", "Structure", "repair", "structure",
]
