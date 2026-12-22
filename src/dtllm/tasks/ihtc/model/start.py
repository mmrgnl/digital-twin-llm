"""Общий старт агента и простых методов: жадное решение по пациентам (детерминировано).

Генератор оставляет только задачи, где жадная эвристика с 50 перезапусками допустима, поэтому
старт допустим у каждой единицы разбиения. Медсестёр к нему подбирает evaluate_plan."""

from .greedy import greedy
from .instance import Instance
from .nursing import Patients

START_RESTARTS = 50


def start_plan(instance: Instance) -> Patients:
    return dict(sorted(greedy(instance, restarts=START_RESTARTS).patients.items()))
