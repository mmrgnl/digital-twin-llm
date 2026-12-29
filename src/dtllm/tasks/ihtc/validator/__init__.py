"""Обёртка официального валидатора и сверка оценщика с ним."""

from .run import ValidatorUnavailable, run_validator

__all__ = ["ValidatorUnavailable", "run_validator"]
