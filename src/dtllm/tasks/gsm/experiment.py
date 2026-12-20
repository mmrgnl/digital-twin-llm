"""Запуск эксперимента семейства A по конфигу YAML (специфика поверх `dtllm.core.config`).

Запуск:  .venv/bin/python -m dtllm.tasks.gsm.experiment experiments/gsm/pilot_tune_stub.yaml
Результаты: derived/experiments/gsm/<run_id>/ (config.yaml, agent/, baselines/, summary.json).
Формат конфига: experiments/gsm/README.md.
"""

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dtllm.core.budget import Budget
from dtllm.core.config import ConfigError, budget_from_config, load_config, new_run_dir
from dtllm.core.harness import run_episode
from dtllm.core.llm.base import AgentModel, AgentReply, ScriptedStub
from dtllm.core.llm.openai_compat import DEFAULT_URL, OpenAICompatModel, load_dotenv

from .baselines import METHODS, common_start, local_search
from .canon.load import load_chain
from .environment import GsmEnvironment
from .model.evaluate import MODELS

FAMILY = "gsm"
_TOP_KEYS = frozenset({"run_id", "family", "split", "chains", "eval_models", "budget", "agent", "baselines", "note"})


def validate(config: dict[str, Any]) -> None:
    unknown = set(config) - _TOP_KEYS
    if unknown:
        raise ConfigError(f"неизвестные ключи конфига: {sorted(unknown)}.")
    if config.get("family", FAMILY) != FAMILY:
        raise ConfigError(f"family должен быть {FAMILY!r}.")
    chains = config["chains"]
    if not isinstance(chains, list) or not chains or not all(isinstance(c, str) for c in chains):
        raise ConfigError("chains: непустой список номеров цепей-строк, например ['01'].")
    eval_models = config["eval_models"]
    if not isinstance(eval_models, list) or not eval_models or not set(eval_models) <= set(MODELS):
        raise ConfigError(f"eval_models: непустой список из {sorted(MODELS)}.")
    if "agent" not in config and "baselines" not in config:
        raise ConfigError("нужен хотя бы один из разделов agent, baselines.")
    methods = (config.get("baselines") or {}).get("methods", [])
    if not set(methods) <= set(METHODS):
        raise ConfigError(f"baselines.methods: из {list(METHODS)}.")


def build_agent_model(section: dict[str, Any]) -> AgentModel:
    kind = section.get("kind")
    if kind == "stub":
        replies = [
            AgentReply(r["tool"], r.get("arguments", {}))
            for r in section.get("replies", [{"tool": "get_case_summary"}, {"tool": "get_current_solution"}])
        ]
        return ScriptedStub(replies)
    if kind == "openai_compat":
        load_dotenv()
        return OpenAICompatModel(
            section["name"], url=section.get("url", DEFAULT_URL), user_agent=section.get("user_agent"),
            timeout=float(section.get("request_timeout", 60.0)),
        )
    raise ConfigError("agent.model.kind: 'stub' или 'openai_compat'.")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def run(config_path: Path, base: Path | None = None) -> Path:
    config = load_config(config_path, required=("run_id", "chains", "eval_models"))
    validate(config)
    budget: Budget = budget_from_config(config.get("budget"))
    out = new_run_dir(FAMILY, config["run_id"], base)
    shutil.copyfile(config_path, out / "config.yaml")
    summary: list[dict[str, Any]] = []
    for chain_id in config["chains"]:
        chain = load_chain(chain_id)
        for eval_model in config["eval_models"]:
            tag = f"chain_{chain_id}_{eval_model}"
            if "agent" in config:
                model = build_agent_model(config["agent"]["model"])
                env = GsmEnvironment(chain, eval_model)
                result = asdict(run_episode(env, model, budget, telemetry=out / "agent" / f"{tag}.jsonl"))
                _write_json(out / "agent" / f"{tag}.json", result)
                summary.append({"kind": "agent", "chain": chain_id, "eval_model": eval_model,
                                "stop_reason": result["stop_reason"], "best_score": result["best_score"],
                                "counters": result["counters"]})
            if "baselines" in config:
                section = config["baselines"]
                k = int(section.get("budget_k", 100))
                start = common_start(chain, eval_model)
                for method in section.get("methods", list(METHODS)):
                    seeds = section.get("seeds", [0]) if method == "random_block" else [0]
                    for seed in seeds:
                        r = asdict(local_search(chain, start, method, k, model=eval_model, seed=seed))
                        suffix = f"_s{seed}" if method == "random_block" else ""
                        _write_json(out / "baselines" / f"{tag}_{method}{suffix}.json", r)
                        summary.append({"kind": "baseline", "chain": chain_id, "eval_model": eval_model,
                                        "method": method, "seed": r["seed"], "budget": k,
                                        "evaluations": r["evaluations"], "start_cost": r["start_cost"],
                                        "best_cost": r["best_cost"]})
    _write_json(out / "summary.json", summary)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="YAML-конфиг эксперимента.")
    args = parser.parse_args(argv)
    try:
        out = run(args.config)
    except (ConfigError, OSError, ValueError, RuntimeError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
