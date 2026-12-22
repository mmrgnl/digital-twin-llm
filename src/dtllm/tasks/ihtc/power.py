"""Расчёт мощности для гипотез семейства C при 20, 30 и 40 независимых задачах.

    python -m dtllm.tasks.ihtc.power

Парная разность (H3, относительный разрыв): односторонний t-тест, стандартизованный эффект
d = средняя разность / стандартное отклонение разностей, мощность по нецентральному t.
Доли (точное попадание): точный односторонний биномиальный тест, одна задача = один кластер
с бинарным исходом (повторы внутри задачи только уменьшают дисперсию).
alpha = 0,025; при поправке Холма на три гипотезы худший уровень 0,025 / 3.
"""

from scipy import stats

SIZES = (20, 30, 40)
ALPHAS = (0.025, 0.025 / 3)
EFFECTS = (0.3, 0.5, 0.8)
SHARES = ((0.5, 0.65), (0.5, 0.75), (0.2, 0.35), (0.2, 0.45))


def paired_power(n: int, effect: float, alpha: float) -> float:
    critical = stats.t.ppf(1 - alpha, n - 1)
    return float(stats.nct.sf(critical, n - 1, effect * n**0.5))


def binomial_power(n: int, p0: float, p1: float, alpha: float) -> float:
    critical = next((k for k in range(n + 1) if stats.binom.sf(k - 1, n, p0) <= alpha), None)
    return 0.0 if critical is None else float(stats.binom.sf(critical - 1, n, p1))


def table() -> str:
    lines = ["| проверка | alpha | " + " | ".join(f"n = {n}" for n in SIZES) + " |",
             "|" + "---|" * (2 + len(SIZES))]
    for alpha in ALPHAS:
        for effect in EFFECTS:
            values = " | ".join(f"{paired_power(n, effect, alpha):.2f}" for n in SIZES)
            lines.append(f"| парная разность, d = {effect} | {alpha:.4f} | {values} |")
        for p0, p1 in SHARES:
            values = " | ".join(f"{binomial_power(n, p0, p1, alpha):.2f}" for n in SIZES)
            lines.append(f"| доля {p1} против порога {p0} | {alpha:.4f} | {values} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
