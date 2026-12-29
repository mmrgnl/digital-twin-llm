"""Сборка официального валидатора из data/ в derived/tools (исходники не меняются).

    python -m dtllm.tasks.ihtc.validator.build

Кроме официального бинарника собирается копия с одной защитной строкой (IHTP_Validator_guarded):
в RoomSkillLevel официальный код для палаты без медсестры читает nurses_vect[-1] (значение не
определено, бывает и отрицательным мусором). Копия нужна только для сверки RoomSkillLevel на
решениях с непокрытыми палатами.
"""

import shutil
import subprocess
from pathlib import Path

from ..paths import JSON_HPP_DIR, VALIDATOR_BINARY, VALIDATOR_SOURCE


GUARD_AFTER = "n = room_shift_nurse[r][s]; // nurse assigned to the room in that shift"
GUARDED_BINARY = VALIDATOR_BINARY.with_name("IHTP_Validator_guarded")


def build(binary: Path = VALIDATOR_BINARY, source: Path = VALIDATOR_SOURCE) -> Path:
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        raise RuntimeError("не найден компилятор C++ (clang++ или g++)")
    binary.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([compiler, "-std=c++17", "-O2", "-w", "-I", str(JSON_HPP_DIR),
                    "-o", str(binary), str(source)], check=True)
    return binary


def build_guarded(binary: Path = GUARDED_BINARY) -> Path:
    text = VALIDATOR_SOURCE.read_text(encoding="utf-8")
    if text.count(GUARD_AFTER) != 1:
        raise RuntimeError("исходник валидатора изменился: не найдена строка для защиты")
    binary.parent.mkdir(parents=True, exist_ok=True)
    source = binary.with_suffix(".cc")
    source.write_text(text.replace(GUARD_AFTER, GUARD_AFTER + "\n      if (n == -1) continue;"), encoding="utf-8")
    return build(binary, source)


if __name__ == "__main__":
    print(build())
    print(build_guarded())
