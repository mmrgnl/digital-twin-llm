"""Простые методы C с бюджетом K вызовов evaluate_plan: случайный жадный, случайный поиск,
локальный поиск, имитация отжига. Рычаги те же, что у агента: по пациенту день, палата,
операционная или отказ; медсестёр подбирает model.nursing."""

from .budgeted import BudgetedEvaluator, BudgetExhausted, MethodResult
from .registry import GRIDS, METHOD_NAMES, run_method

__all__ = ["BudgetedEvaluator", "BudgetExhausted", "MethodResult", "GRIDS", "METHOD_NAMES", "run_method"]
