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
    agent = commands.add_parser("agent", parents=[output], help="Прогнать эпизод агента через OpenRouter.")
    agent.add_argument("case", type=Path)
    agent.add_argument("--model", required=True, help="ID модели OpenRouter, например vendor/name:free.")
    agent.add_argument("--url", default=None, help="Свой endpoint chat/completions (например, локальный llama.cpp).")
    agent.add_argument("--api-key", default=None, help="Ключ вместо OPENROUTER_API_KEY из окружения.")
    agent.add_argument("--user-agent", default=None, help="User-Agent для endpoint, которому нужен свой (Kimi).")
    agent.add_argument("--request-timeout", type=float, default=60.0, help="Таймаут одного запроса к модели, с.")
    agent.add_argument("--evaluations", type=int, default=50, help="Лимит вызовов оценщика.")
    agent.add_argument("--model-calls", type=int, default=30, help="Лимит вызовов модели.")
    agent.add_argument("--graph-reads", type=int, default=100, help="Лимит чтений графа.")
    agent.add_argument("--seconds", type=float, default=600.0, help="Лимит времени эпизода.")
    agent.add_argument("--max-tokens", type=int, default=None, help="Лимит суммарных токенов.")
    agent.add_argument("--telemetry", type=Path, default=None, help="Путь к новому файлу телеметрии JSONL.")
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
        elif args.command == "agent":
            from .core.harness import run_episode
            from .core.openrouter import _DEFAULT_URL, OpenRouterModel, load_dotenv
            from .core.task import Budget
            from .tasks.gsm.environment import GsmEnvironment
            load_dotenv()
            budget = Budget(
                max_evaluations=args.evaluations, max_graph_reads=args.graph_reads,
                max_model_calls=args.model_calls, max_seconds=args.seconds,
                max_tokens=args.max_tokens,
            )
            model = OpenRouterModel(
                args.model, api_key=args.api_key, url=args.url or _DEFAULT_URL,
                user_agent=args.user_agent, timeout=args.request_timeout,
            )
            result = asdict(run_episode(
                GsmEnvironment(load_case(args.case)), model, budget, telemetry=args.telemetry,
            ))
            result["model"] = args.model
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
