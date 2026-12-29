"""Прогон эпизодов подготовленного прогона на модели через API.

    python -m dtllm.runs_api --family gsm|salbp|ihtc --run-id ID --agent-model МЕТКА --model ID_МОДЕЛИ \\
        --provider openai|anthropic [--base-url URL] [--key-env ИМЯ] [--parallel N] [--max-turns N] \\
        [--episodes ep0001 ep0002] [--resume]

Прогон готовится обычным `runs.prepare` (с `--lazy`); после эпизодов идут обычные `runs.audit`, `runs.collect`,
`runs.baselines`, `runs.episode_stats`, `analysis_report`. Инструкция: `docs/run_other_models.md`.
Ключ берётся из переменной окружения или `.env` в корне репозитория и никуда не записывается.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

from dtllm.core.llm.openai_compat import load_dotenv
from dtllm.core.paths import REPO_ROOT

from .families import CALL_PREFIX, FAMILIES, RunsApiError, load_run
from .providers import AnthropicChat, ApiError, OpenAIChat, Retry
from .runner import DEFAULT_MAX_TURNS, Options, execute

KEY_ENV = {"openai": "OPENROUTER_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
DEFAULT_URL = {"openai": "https://openrouter.ai/api/v1", "anthropic": None}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m dtllm.runs_api", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=FAMILIES)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--agent-model", required=True, help="метка модели из плана (agent_models)")
    ap.add_argument("--model", required=True, help="точный id модели у сервиса")
    ap.add_argument("--provider", required=True, choices=("openai", "anthropic"))
    ap.add_argument("--base-url", default=None, help="openai: по умолчанию OpenRouter; anthropic: по умолчанию SDK")
    ap.add_argument("--key-env", default=None, help="имя переменной с ключом (по умолчанию по провайдеру)")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    ap.add_argument("--max-tokens", type=int, default=None, help="предел токенов одного ответа")
    ap.add_argument("--extra-body", default=None, help="JSON с дополнительными полями запроса (рассуждения и т. п.)")
    ap.add_argument("--retries", type=int, default=8, help="попыток на один запрос API")
    ap.add_argument("--retry-delay", type=float, default=4.0)
    ap.add_argument("--request-timeout", type=float, default=600.0)
    ap.add_argument("--episodes", nargs="+", default=[])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--call-prefix", default=None, help="строка команды в промпте (по умолчанию как у прежних прогонов)")
    return ap


def main(argv: list[str] | None = None, *, derived: Path | None = None, closed: Path | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        load_dotenv(REPO_ROOT)
        key_env = args.key_env or KEY_ENV[args.provider]
        base_url = args.base_url or DEFAULT_URL[args.provider]
        key = os.environ.get(key_env, "")
        local = bool(base_url) and urlsplit(base_url).hostname in LOCAL_HOSTS
        if not key and not local:
            raise RunsApiError(f"нет ключа: задайте переменную {key_env} (например в .env) или --key-env")
        if base_url and (urlsplit(base_url).username or urlsplit(base_url).password or urlsplit(base_url).query):
            raise RunsApiError("--base-url не должен содержать логин, пароль или параметры")
        extra = json.loads(args.extra_body) if args.extra_body else {}
        if not isinstance(extra, dict):
            raise RunsApiError("--extra-body: JSON-объект")
        retry = Retry(attempts=max(1, args.retries), delay=args.retry_delay, timeout=args.request_timeout)
        cls = OpenAIChat if args.provider == "openai" else AnthropicChat

        def factory():
            return cls(args.model, base_url, key or "no-auth", retry=retry, max_tokens=args.max_tokens,
                       extra_body=extra)

        run = load_run(args.family, args.run_id, derived=derived, closed=closed)
        info = {"model": args.model, "provider": args.provider, "base_url": base_url, "max_tokens": args.max_tokens,
                "extra_body": extra}
        counts = execute(run, Options(args.agent_model, info, factory, parallel=args.parallel,
                                      max_turns=args.max_turns, episodes=tuple(args.episodes), resume=args.resume,
                                      call_prefix=args.call_prefix, secrets=(key,) if key else ()))
    except (RunsApiError, ApiError, OSError, ValueError, KeyError) as exc:
        message = str(exc)
        secret = os.environ.get(args.key_env or KEY_ENV[args.provider], "")
        print(f"runs_api: {message.replace(secret, '***') if secret else message}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("runs_api: прервано; продолжить: та же команда с --resume", file=sys.stderr)
        return 130
    print("итог: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    print(f"транскрипты: {run.transcripts}")
    print(f"для runs.audit: --call-prefix {args.call_prefix or CALL_PREFIX[args.family]}")
    return 1 if counts.get("api_error") or counts.get("infra_error") else 0
