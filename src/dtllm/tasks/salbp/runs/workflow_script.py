"""Генерация скрипта workflow для запуска эпизодов агентов B: токены передаются программно, без участия модели.

    .venv/bin/python -m dtllm.tasks.salbp.runs.workflow_script --run-id ID --out-dir DIR \\
        [--call-prefix /private/tmp/dtllm-agent/ep] [--slices N] \\
        [--model-id АЛИАС=ID ...]

Тот же механизм, что у A-v2 (`dtllm.tasks.gsm.runs.workflow_script`: тело JS и разбиение на срезы взяты оттуда без
изменений), но манифест и шаблоны B. Токены читаются только из открытого манифеста прогона
(`derived/experiments/salbp/<run_id>/episodes.json`; у test он тоже содержит токен, вариант, модель агента и
бюджет; приватный манифест, пути, единицы и эталоны не читаются и в вывод не попадают) и встраиваются в JS
литералом. Для каждого сочетания (вариант, бюджет) один шаблон промпта с буквальным `{TOKEN}`; перед записью
для КАЖДОГО эпизода проверяется, что подстановка токена в шаблон побайтно равна `render_agent_prompt`.
Каждый токен встречается в скрипте ровно один раз. Печатаются только пути файлов и числа эпизодов.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from dtllm.tasks.gsm.runs.prompt import DEFAULT_PYTHON
from dtllm.tasks.gsm.runs.workflow_script import PLACEHOLDER, parse_model_ids, render_script, split_slices

from .prompt import TEMPLATE_NAME, render_agent_prompt
from .units import RunContext


def load_manifest(run_id: str, ctx: RunContext | None = None) -> dict:
    import json
    ctx = ctx or RunContext.default()
    return json.loads((ctx.derived / "experiments" / "salbp" / run_id / "episodes.json").read_text(encoding="utf-8"))


def build_data(manifest: dict, *, call_prefix: str | None = None, python_cmd: str = DEFAULT_PYTHON,
               template: str | None = None) -> dict:
    """Шаблоны и эпизоды (token, agent_model, variant, template_key) с проверкой побайтного совпадения промптов."""
    template = template or manifest.get("prompt_template") or TEMPLATE_NAME
    if template != manifest.get("prompt_template", template):
        raise ValueError(f"шаблон {template} не совпадает с шаблоном манифеста {manifest.get('prompt_template')}")
    kw = dict(python_cmd=python_cmd, socket=manifest.get("socket"), call_prefix=call_prefix, template=template)
    templates: dict[str, str] = {}
    episodes = []
    for ep in manifest["episodes"]:
        token = ep["token"]
        if not token or PLACEHOLDER in token or any(c in token for c in "\n\r\0"):
            raise ValueError(f"недопустимый токен в эпизоде {ep.get('episode')}")
        key = f"{ep['variant']}_b{ep['budget']}"
        if key not in templates:
            text = render_agent_prompt(PLACEHOLDER, ep["variant"], ep["budget"], **kw)
            if text.count(PLACEHOLDER) < 1:
                raise ValueError("в шаблоне нет места для токена")
            templates[key] = text
        if templates[key].replace(PLACEHOLDER, token) != render_agent_prompt(token, ep["variant"], ep["budget"], **kw):
            raise ValueError(f"промпт эпизода {ep.get('episode')} не совпал с runs.prompt")
        episodes.append({"token": token, "agent_model": ep["agent_model"], "variant": ep["variant"], "template_key": key})
    return {"templates": [{"key": k, "text": t} for k, t in templates.items()], "episodes": episodes}


def generate(run_id: str, out_dir: Path, *, slices: int = 1, call_prefix: str | None = None,
             python_cmd: str = DEFAULT_PYTHON, template: str | None = None, ctx: RunContext | None = None,
             model_ids: dict[str, str] | None = None) -> list[Path]:
    manifest = load_manifest(run_id, ctx)
    data = build_data(manifest, call_prefix=call_prefix, python_cmd=python_cmd, template=template)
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--slices", type=int, default=1)
    ap.add_argument("--call-prefix", default=None)
    ap.add_argument("--python", default=DEFAULT_PYTHON)
    ap.add_argument("--template", default=None)
    ap.add_argument("--model-id", action="append", metavar="АЛИАС=ID",
                    help="точный id модели вместо алиаса, например sonnet=claude-sonnet-5-5 (можно повторять)")
    args = ap.parse_args(argv)
    try:
        paths = generate(args.run_id, args.out_dir, slices=args.slices, call_prefix=args.call_prefix,
                         python_cmd=args.python, template=args.template,
                         model_ids=parse_model_ids(args.model_id))
    except (OSError, ValueError, KeyError) as exc:
        print(f"workflow_script: {exc}", file=sys.stderr)
        return 1
    for p in paths:
        n = len(re.findall(r'"template_key"', p.read_text(encoding="utf-8")))
        print(f"{p}: эпизодов {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
