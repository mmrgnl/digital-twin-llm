"""Запуск официального валидатора и разбор его вывода в 17 показателей."""

import json
import re
import subprocess
import tempfile
from pathlib import Path

from ..model.evaluate import COSTS, VIOLATIONS
from ..paths import VALIDATOR_BINARY


class ValidatorUnavailable(RuntimeError):
    pass


def run_validator(instance: Path | dict, solution: Path | dict, binary: Path = VALIDATOR_BINARY) -> dict:
    """Возвращает violations, costs (невзвешенные), total_violations, total_cost."""
    if not Path(binary).exists():
        raise ValidatorUnavailable(f"нет бинарника валидатора {binary}; соберите: "
                                   "python -m dtllm.tasks.ihtc.validator.build")
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for name, value in (("instance.json", instance), ("solution.json", solution)):
            if isinstance(value, dict):
                path = Path(tmp) / name
                path.write_text(json.dumps(value), encoding="utf-8")
                value = path
            paths.append(str(value))
        done = subprocess.run([str(binary), *paths], capture_output=True, text=True, timeout=120)
    if done.returncode != 0:
        raise RuntimeError(f"валидатор завершился с кодом {done.returncode}: {done.stderr.strip()[:500]}")
    out = done.stdout
    violations = {name: int(re.search(rf"^{name}\.*(-?\d+)$", out, re.M).group(1)) for name in VIOLATIONS}
    costs = {name: int(re.search(rf"^{name}\.*-?\d+ \(\s*-?\d+ X\s*(-?\d+)\)", out, re.M).group(1))
             for name in COSTS}
    return {"violations": violations, "costs": costs,
            "total_violations": int(re.search(r"Total violations = (-?\d+)", out).group(1)),
            "total_cost": int(re.search(r"Total cost = (-?\d+)", out).group(1))}
