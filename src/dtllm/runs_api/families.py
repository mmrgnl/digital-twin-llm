"""Привязка исполнителя к семействам A (gsm), B (salbp), C (ihtc): каталоги прогона и тот же промпт, что печатает
`runs.prompt` семейства. Исполнителю нужен только открытый манифест прогона (у test в нём токены, варианты и модели)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from dtllm.core.paths import DERIVED_DIR, closed_dir

FAMILIES = ("gsm", "salbp", "ihtc")
# Команда агента в промпте: та же строка, что у прежних прогонов. Ничего по этому пути не запускается и не нужно.
CALL_PREFIX = {"gsm": "/private/tmp/dtllm-agent/ep", "salbp": "/private/tmp/dtllm-agent/ep",
               "ihtc": "/private/tmp/dtllm-agent/epc"}
# прежняя обёртка C (epc) печатала ответы одной строкой (DTLLM_EPISODES_COMPACT=1), A и B (ep) с отступами
COMPACT = {"gsm": False, "salbp": False, "ihtc": True}


class RunsApiError(ValueError):
    """Ошибка настройки прогона (не ошибка модели)."""


@dataclass(frozen=True)
class Run:
    family: str
    run_id: str
    manifest: dict
    public: Path              # derived/experiments/<семейство>/<run_id>
    data: Path                # журналы и транскрипты: у test закрытая папка прогона

    @property
    def is_test(self) -> bool:
        return bool(self.manifest.get("test"))

    @property
    def transcripts(self) -> Path:
        return self.data / "transcripts"


def _closed(family: str) -> Path:
    if family == "gsm":
        return closed_dir()
    if family == "salbp":
        from dtllm.tasks.salbp.paths import closed_dir_b
        return closed_dir_b()
    from dtllm.tasks.ihtc.paths import closed_dir_c
    return closed_dir_c()


def load_run(family: str, run_id: str, *, derived: Path | None = None, closed: Path | None = None) -> Run:
    from dtllm.tasks.gsm.runs.plan import check_run_id
    if family not in FAMILIES:
        raise RunsApiError(f"семейство: одно из {FAMILIES}")
    check_run_id(run_id)
    public = (derived or DERIVED_DIR) / "experiments" / family / run_id
    path = public / "episodes.json"
    if not path.exists():
        raise RunsApiError(f"нет {path}: сначала runs.prepare")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    data = public
    if manifest.get("test"):
        data = (closed or _closed(family)) / "runs" / run_id
        if not data.is_dir():
            raise RunsApiError(f"нет каталога прогона в закрытой папке: {data} (проверьте DTLLM_CLOSED_DIR*; "
                               "для волны A-v2 это .../A/v2)")
    return Run(family, run_id, manifest, public, data)


def template_sha256(family: str, name: str) -> str:
    if family == "gsm":
        from dtllm.tasks.gsm.runs.prompt import template_sha256 as sha
    elif family == "salbp":
        from dtllm.tasks.salbp.runs.prompt import template_sha256 as sha
    else:
        from dtllm.tasks.ihtc.runs.prompt import template_sha256 as sha
    return sha(name)


def build_prompt(run: Run, ep: dict, call_prefix: str) -> str:
    """Тот же промпт, что печатает `runs.prompt --call-prefix` этого семейства."""
    token, template = ep["token"], run.manifest.get("prompt_template")
    socket = run.manifest.get("socket")
    if run.family == "gsm":
        from dtllm.tasks.gsm.runs.prompt import render_agent_prompt
        return render_agent_prompt(token, ep["variant"], ep["budget"], socket=socket, call_prefix=call_prefix,
                                   template=template, cost_info=ep.get("cost_info", "full"))
    if run.family == "salbp":
        from dtllm.tasks.salbp.runs.prompt import render_agent_prompt
        return render_agent_prompt(token, ep["variant"], ep["budget"], socket=socket, call_prefix=call_prefix,
                                   template=template)
    from dtllm.tasks.ihtc.runs.prompt import render_agent_prompt
    return render_agent_prompt(token, ep["budget"], socket=socket, call_prefix=call_prefix, template=template,
                               min_evaluations=ep.get("min_evaluations", 0))
