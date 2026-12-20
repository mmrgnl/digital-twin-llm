"""Запуск одного эпизода агента на цепи семейства A.

Пример (подставная модель, без API):
    .venv/bin/python -m dtllm.tasks.gsm.agent_cli 01 --eval-model corrected --stub

Пример (живая модель через OpenRouter; ключ из .env или --api-key):
    .venv/bin/python -m dtllm.tasks.gsm.agent_cli 07 --model vendor/name:free --evaluations 50
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from dtllm.core.budget import Budget
from dtllm.core.harness import EpisodeResult, run_episode
from dtllm.core.llm.base import AgentModel, AgentReply, ScriptedStub
from dtllm.core.llm.openai_compat import DEFAULT_URL, OpenAICompatModel, load_dotenv

from .canon.load import load_chain
from .environment import GsmEnvironment
from .model.evaluate import MODELS


def stub_model() -> ScriptedStub:
    """Подставная модель для проверки конвейера: читает описание и завершает эпизод."""
    return ScriptedStub([AgentReply("get_case_summary"), AgentReply("get_current_solution")])


def run_chain_episode(
    chain_id: str, eval_model: str, model: AgentModel, budget: Budget, telemetry: Path | None = None,
) -> EpisodeResult:
    env = GsmEnvironment(load_chain(chain_id), eval_model)
    return run_episode(env, model, budget, telemetry=telemetry)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("chain", help="Номер цепи из canon/A, например 01.")
    parser.add_argument("--eval-model", choices=sorted(MODELS), default="moncayo", help="Модель оценки.")
    parser.add_argument("--model", help="ID модели (например, vendor/name:free).")
    parser.add_argument("--stub", action="store_true", help="Подставная модель без API (проверка конвейера).")
    parser.add_argument("--url", default=None, help="Свой endpoint chat/completions (например, локальный llama.cpp).")
    parser.add_argument("--api-key", default=None, help="Ключ вместо OPENROUTER_API_KEY из окружения.")
    parser.add_argument("--user-agent", default=None, help="User-Agent для endpoint, которому нужен свой (Kimi).")
    parser.add_argument("--request-timeout", type=float, default=60.0, help="Таймаут одного запроса к модели, с.")
    parser.add_argument("--evaluations", type=int, default=50, help="Лимит вызовов оценщика.")
    parser.add_argument("--model-calls", type=int, default=30, help="Лимит вызовов модели.")
    parser.add_argument("--reads", "--graph-reads", dest="reads", type=int, default=100, help="Лимит чтений.")
    parser.add_argument("--seconds", type=float, default=600.0, help="Лимит времени эпизода.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Лимит суммарных токенов.")
    parser.add_argument("--telemetry", type=Path, default=None, help="Путь к новому файлу журнала JSONL.")
    parser.add_argument("--output", type=Path, default=None, help="Сохранить итог JSON в новый файл UTF-8.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not args.stub and not args.model:
            raise ValueError("Укажите --model или --stub.")
        budget = Budget(
            max_evaluations=args.evaluations, max_reads=args.reads, max_model_calls=args.model_calls,
            max_seconds=args.seconds, max_tokens=args.max_tokens,
        )
        if args.stub:
            model: AgentModel = stub_model()
        else:
            load_dotenv()
            model = OpenAICompatModel(
                args.model, api_key=args.api_key, url=args.url or DEFAULT_URL,
                user_agent=args.user_agent, timeout=args.request_timeout,
            )
        result = asdict(run_chain_episode(args.chain, args.eval_model, model, budget, args.telemetry))
        result["model"] = "stub" if args.stub else args.model
        result["eval_model"] = args.eval_model
        text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output is None:
            print(text)
        else:
            with args.output.open("x", encoding="utf-8", newline="\n") as file:
                file.write(text + "\n")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
