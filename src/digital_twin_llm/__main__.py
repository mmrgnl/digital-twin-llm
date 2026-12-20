"""Командный запуск учебного стенда и сверки открытой цепи."""

import argparse
import json
import sys
from dataclasses import asdict
from decimal import InvalidOperation
from pathlib import Path

from .tasks.gsm.canon import load_candidate, load_case
from .tasks.gsm.gsm import evaluate
from .tasks.gsm.willems import OPEN_INSTANCES, compare_willems, read_willems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    output = argparse.ArgumentParser(add_help=False)
    output.add_argument("--output", type=Path, help="Сохранить JSON в новый файл UTF-8.")
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("evaluate", parents=[output], help="Оценить YAML/JSON канон и отдельный кандидат.")
    score.add_argument("case", type=Path)
    score.add_argument("candidate", type=Path)
    for command, instances, help_text in (
        ("willems", OPEN_INSTANCES, "Сверить опубликованный план Willems №01–04."),
        ("willems02", ("02",), "Сверить опубликованный план Willems №02."),
    ):
        calibration = commands.add_parser(command, parents=[output], help=help_text)
        calibration.add_argument("archive", type=Path, help="Каталог с supply_chains_data/ и sol_gurobi/.")
        calibration.add_argument("--instance", choices=instances, default="02")
        calibration.add_argument("--canon", action="store_true", help="Вместо сверки вывести канонический JSON.")
    reference = commands.add_parser("reference", parents=[output], help="Построить независимый эталон для канона.")
    reference.add_argument("case", type=Path)
    reference.add_argument("--time-limit", type=float, default=30.0, help="Лимит HiGHS в секундах.")
    reference.add_argument("--max-choices", type=int, default=200_000, help="Лимит размера постановки.")
    args = parser.parse_args(argv)

    try:
        if args.command == "evaluate":
            result = asdict(evaluate(load_case(args.case), load_candidate(args.candidate)))
        elif args.command == "reference":
            try:
                from .tasks.gsm.reference import ReferenceLimits, solve_reference
            except ImportError as error:
                raise ValueError("Для расчёта эталона запустите uv с --extra solver.") from error
            limits = ReferenceLimits(time_limit_seconds=args.time_limit, max_choices=args.max_choices)
            result = asdict(solve_reference(load_case(args.case), limits))
            if result["candidate"] is not None:
                result["candidate"]["schema_version"] = 1
        elif args.canon:
            result = read_willems(args.archive, args.instance)
        else:
            result = compare_willems(args.archive, args.instance)
        text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output is None:
            print(text)
        else:
            with args.output.open("x", encoding="utf-8", newline="\n") as file:
                file.write(text + "\n")
    except (OSError, ValueError, InvalidOperation) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
