"""Генерация скрипта workflow для запуска эпизодов агентов (A-v2): токены передаются программно.

    .venv/bin/python -m dtllm.tasks.gsm.runs.workflow_script --run-id ID --out-dir DIR \\
        [--call-prefix /private/tmp/dtllm-agent/ep] [--slices N] [--template agent_shell_v3]

Урок A-v1 (`docs/report_A.md`, раздел 6): список токенов прошёл через ответ модели, и один токен исказился.
Здесь токены берутся только из файла манифеста прогона (`derived/experiments/gsm/<run_id>/episodes.json`;
у test открытый манифест тоже содержит токен, вариант, модель агента и бюджет, которых достаточно: приватный
манифест, пути, единицы и эталоны не читаются и в вывод не попадают) и встраиваются в JS как литерал.
Модель их не видит и не пересказывает.

Для каждого сочетания (вариант, бюджет) один шаблон промпта с буквальным `{TOKEN}`. Перед записью файла
для КАЖДОГО эпизода проверяется, что подстановка токена в шаблон побайтно равна `render_agent_prompt`
(то же, что печатает `runs.prompt`); иначе ошибка. Каждый токен встречается в скрипте ровно один раз
(в списке эпизодов). `--slices N` делит эпизоды по кругу на N скриптов (запуск каждого — отдельный workflow).
Агенты: `agentType: 'Explore'`, `model` по эпизоду (haiku, sonnet), параллельность задаёт сам workflow.
Результат скрипта: число эпизодов и список токенов тех, чей агент завершился ошибкой (для перезапуска).
Печатаются только пути файлов и числа эпизодов.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from dtllm.tasks.gsm.split.layout import Layout

from .prompt import DEFAULT_PYTHON, render_agent_prompt, template_name

PLACEHOLDER = "{TOKEN}"
_JS_BAD = {"\u2028": "\\u2028", "\u2029": "\\u2029"}


def _js_literal(obj) -> str:
    text = json.dumps(obj, ensure_ascii=False)
    for ch, esc in _JS_BAD.items():
        text = text.replace(ch, esc)
    return text


def load_manifest(run_id: str, layout: Layout | None = None) -> dict:
    layout = layout or Layout.default()
    return json.loads((layout.derived / "experiments" / "gsm" / run_id / "episodes.json").read_text(encoding="utf-8"))


def build_data(manifest: dict, *, call_prefix: str | None = None, python_cmd: str = DEFAULT_PYTHON,
               template: str | None = None) -> dict:
    """Шаблоны и эпизоды (token, agent_model, variant, template_key) с проверкой побайтного совпадения промптов."""
    template = template or manifest.get("prompt_template") or "agent_shell_v2"
    if template != manifest.get("prompt_template", template):
        raise ValueError(f"шаблон {template} не совпадает с шаблоном манифеста {manifest.get('prompt_template')}")
    socket = manifest.get("socket")
    base_kw = dict(python_cmd=python_cmd, socket=socket, call_prefix=call_prefix, template=template)
    templates: dict[str, str] = {}
    episodes = []
    for ep in manifest["episodes"]:
        token = ep["token"]
        if not token or PLACEHOLDER in token or any(c in token for c in "\n\r\0"):
            raise ValueError(f"недопустимый токен в эпизоде {ep.get('episode')}")
        cost_info = ep.get("cost_info", "full")
        kw = dict(base_kw, cost_info=cost_info)
        key = f"{ep['variant']}_b{ep['budget']}" + (f"_{cost_info}" if cost_info != "full" else "")
        if key not in templates:
            text = render_agent_prompt(PLACEHOLDER, ep["variant"], ep["budget"], **kw)
            if text.count(PLACEHOLDER) < 1:
                raise ValueError("в шаблоне нет места для токена")
            templates[key] = text
        expected = render_agent_prompt(token, ep["variant"], ep["budget"], **kw)
        if templates[key].replace(PLACEHOLDER, token) != expected:
            raise ValueError(f"промпт эпизода {ep.get('episode')} не совпал с runs.prompt")
        episodes.append({"token": token, "agent_model": ep["agent_model"], "variant": ep["variant"],
                         "cost_info": cost_info, "template_key": key})
    return {"templates": [{"key": k, "text": t} for k, t in templates.items()], "episodes": episodes}


def parse_model_ids(items: list[str] | None) -> dict[str, str]:
    """`["sonnet=claude-sonnet-5-5"]` -> словарь: точный id модели вместо алиаса из манифеста."""
    out: dict[str, str] = {}
    for item in items or []:
        alias, sep, model_id = item.partition("=")
        if not sep or not alias or not model_id or alias in out:
            raise ValueError(f"--model-id: ожидается АЛИАС=ID без повторов, получено {item!r}")
        out[alias] = model_id
    return out


def render_script(run_id: str, slice_name: str, data: dict) -> str:
    meta = {"name": f"episodes-{run_id}-{slice_name}", "description":
            f"Запуск эпизодов агентов прогона {run_id}, срез {slice_name}: субагенты Explore, токены встроены из манифеста",
            "phases": [{"title": "Episodes"}]}
    d = {"run_id": run_id, "slice": slice_name, **data}
    return f"""export const meta = {_js_literal(meta)}
const D = {_js_literal(d)}
phase('Episodes')
const TPL = {{}}
for (const t of D.templates) TPL[t.key] = t.text
const bad = D.episodes.filter(e => !TPL[e.template_key])
if (bad.length) return {{ error: 'нет шаблона', bad: bad.length }}
const res = await parallel(D.episodes.map((e, i) => () =>
  agent(TPL[e.template_key].split('{PLACEHOLDER}').join(e.token),
    {{ label: D.slice + ':' + i + ':' + e.agent_model + ':' + e.variant, phase: 'Episodes', model: e.model_id || e.agent_model, agentType: 'Explore' }})
    .then(r => ({{ token: e.token, ok: true }}), err => ({{ token: e.token, ok: false, error: String(err).slice(0, 300) }}))))
const out = res.filter(Boolean)
return {{ slice: D.slice, n: D.episodes.length, ok: out.filter(r => r.ok).length, failed: out.filter(r => !r.ok), missing: D.episodes.length - out.length }}
"""


def split_slices(episodes: list[dict], n: int) -> list[list[dict]]:
    if n < 1:
        raise ValueError("--slices: целое >= 1")
    return [episodes[i::n] for i in range(n) if episodes[i::n]]


def generate(run_id: str, out_dir: Path, *, slices: int = 1, call_prefix: str | None = None,
             python_cmd: str = DEFAULT_PYTHON, template: str | None = None, layout: Layout | None = None,
             model_ids: dict[str, str] | None = None) -> list[Path]:
    manifest = load_manifest(run_id, layout)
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
        template = template_name(args.template) if args.template else None
        paths = generate(args.run_id, args.out_dir, slices=args.slices, call_prefix=args.call_prefix,
                         python_cmd=args.python, template=template, model_ids=parse_model_ids(args.model_id))
    except (OSError, ValueError, KeyError) as exc:
        print(f"workflow_script: {exc}", file=sys.stderr)
        return 1
    for p in paths:
        n = len(re.findall(r'"template_key"', p.read_text(encoding="utf-8")))
        print(f"{p}: эпизодов {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
