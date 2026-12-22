"""Скрипт workflow для эпизодов агентов C: токены берутся из манифеста программно, без участия модели.

    .venv/bin/python -m dtllm.tasks.ihtc.runs.workflow_script --run-id ID --out-dir DIR \\
        [--call-prefix /private/tmp/dtllm-agent/epc] [--slices N] [--model-id АЛИАС=ID ...]

Тело JS и разбиение на срезы взяты из `dtllm.tasks.gsm.runs.workflow_script`; читается только открытый манифест
(`derived/experiments/ihtc/<run_id>/episodes.json`). Перед записью для каждого эпизода проверяется, что
подстановка токена в шаблон побайтно равна `render_agent_prompt`. Печатаются только пути файлов и числа.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dtllm.tasks.gsm.runs.prompt import DEFAULT_PYTHON
from dtllm.tasks.gsm.runs.workflow_script import PLACEHOLDER, parse_model_ids, render_script, split_slices

from .prompt import render_agent_prompt
from .units import RunContext


def build_data(manifest: dict, *, call_prefix: str | None = None, python_cmd: str = DEFAULT_PYTHON) -> dict:
    kw = dict(python_cmd=python_cmd, socket=manifest.get("socket"), call_prefix=call_prefix,
              template=manifest.get("prompt_template"))
    templates: dict[str, str] = {}
    episodes = []
    for ep in manifest["episodes"]:
        token = ep["token"]
        if not token or PLACEHOLDER in token or any(c in token for c in "\n\r\0"):
            raise ValueError(f"недопустимый токен в эпизоде {ep.get('episode')}")
        key = f"{ep['variant']}_b{ep['budget']}"
        minimum = ep.get("min_evaluations", 0)
        if minimum:
            key += f"_m{minimum}"
        if key not in templates:
            templates[key] = render_agent_prompt(PLACEHOLDER, ep["budget"], min_evaluations=minimum, **kw)
            if PLACEHOLDER not in templates[key]:
                raise ValueError("в шаблоне нет места для токена")
        if templates[key].replace(PLACEHOLDER, token) != render_agent_prompt(token, ep["budget"], min_evaluations=minimum, **kw):
            raise ValueError(f"промпт эпизода {ep.get('episode')} не совпал с runs.prompt")
        episodes.append({"token": token, "agent_model": ep["agent_model"], "variant": ep["variant"],
                         "template_key": key})
    return {"templates": [{"key": k, "text": t} for k, t in templates.items()], "episodes": episodes}


def generate(run_id: str, out_dir: Path, *, slices: int = 1, call_prefix: str | None = None,
             python_cmd: str = DEFAULT_PYTHON, ctx: RunContext | None = None,
             model_ids: dict[str, str] | None = None) -> list[Path]:
    ctx = ctx or RunContext.default()
    manifest = json.loads((ctx.run_dir(run_id) / "episodes.json").read_text(encoding="utf-8"))
    data = build_data(manifest, call_prefix=call_prefix, python_cmd=python_cmd)
    if model_ids:
        unknown = set(model_ids) - {e["agent_model"] for e in data["episodes"]}
        if unknown:
            raise ValueError(f"--model-id: в манифесте нет моделей {sorted(unknown)}")
        for e in data["episodes"]:
            e["model_id"] = model_ids.get(e["agent_model"], e["agent_model"])
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, eps in enumerate(split_slices(data["episodes"], slices)):
        keys = {e["template_key"] for e in eps}
        part = {"templates": [t for t in data["templates"] if t["key"] in keys], "episodes": eps}
        name = chr(ord("A") + k) if slices <= 26 else str(k)
        path = out_dir / f"workflow_{run_id}_{name}.js"
        path.write_text(render_script(run_id, name, part), encoding="utf-8")
        path.chmod(0o600)
        paths.append(path)
    return paths


def main(argv: list[str] | None = None, ctx: RunContext | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--slices", type=int, default=1)
    ap.add_argument("--call-prefix", default=None)
    ap.add_argument("--python", default=DEFAULT_PYTHON)
    ap.add_argument("--model-id", action="append", metavar="АЛИАС=ID",
                    help="точный id модели вместо алиаса (можно повторять)")
    args = ap.parse_args(argv)
    try:
        paths = generate(args.run_id, args.out_dir, slices=args.slices, call_prefix=args.call_prefix,
                         python_cmd=args.python, ctx=ctx, model_ids=parse_model_ids(args.model_id))
    except (OSError, ValueError, KeyError) as exc:
        print(f"workflow_script: {exc}", file=sys.stderr)
        return 1
    for p in paths:
        print(f"{p}: эпизодов {p.read_text(encoding='utf-8').count(chr(34) + 'token' + chr(34) + ':')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
