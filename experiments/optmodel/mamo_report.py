"""MAMO ComplexLP, 178 задач вне настройки (docs/preregistration_E_mamo.md). Запускать после audit и report.

.venv/bin/python experiments/optmodel/mamo_report.py test_E_mamo
"""
import json
import sys

from dtllm.tasks.optmodel.analysis import accuracy, binom_p, interval, mcnemar
from dtllm.tasks.optmodel.runs import run_dir

rows = [json.loads(x) for x in open(run_dir(sys.argv[1]) / "records.jsonl")]
for cond in ("solver", "single"):
    for tol in ("1e-06", "0.0001", "0.001"):
        x = [r for r in rows if r["condition"] == cond]
        k, n = sum(r["correct"][tol] for r in x), len(x)
        print(cond, "допуск", tol, f"{k}/{n} = {100 * k / n:.1f}%", [round(100 * v, 1) for v in interval(k, n)],
              "p (выше 93,1%) =", round(binom_p(k, n, 0.931), 4), "без учёта аудита", sum(r["raw"][tol] for r in x))
print("solver против single:", mcnemar(rows))
