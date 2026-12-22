"""Оценщик IHTP (строго по IHTP_Validator.cc), структуры решения и жадная эвристика."""

from .evaluate import COSTS, VIOLATIONS, Evaluation, evaluate
from .instance import Instance
from .solution import Solution

__all__ = ["COSTS", "VIOLATIONS", "Evaluation", "Instance", "Solution", "evaluate"]
