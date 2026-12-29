"""Точный решатель IHTP на CP-SAT (полная задача: пациенты, палаты, операционные, медсёстры)."""

from .cpsat import ExactResult, solve

__all__ = ["ExactResult", "solve"]
