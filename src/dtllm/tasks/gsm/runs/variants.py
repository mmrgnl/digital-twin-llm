"""Варианты агента (план этапа 6, предрегистрация раздел 5).

V1 «одна попытка»: MCP graph, бюджет evaluate = 1, без обратной связи. Отличие от плана («один запрос
без инструментов»): у крупных цепей данные не помещаются в промпт, поэтому агент получает те же
инструменты чтения, но одну оценку и сдачу.
V2: MCP graph, обратная связь выключена, бюджет K.
V3: MCP graph, обратная связь включена, бюджет K (основной).
V4: MCP flat (плоский JSON), обратная связь включена, бюджет K.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    name: str
    tools: str       # graph | flat
    feedback: str    # on | off
    one_shot: bool   # бюджет evaluate = 1 вместо K
    description: str

    def budget(self, k: int) -> int:
        return 1 if self.one_shot else k


VARIANTS: dict[str, Variant] = {v.name: v for v in (
    Variant("V1", "graph", "off", True, "одна попытка: MCP graph, бюджет evaluate 1, без обратной связи"),
    Variant("V2", "graph", "off", False, "MCP graph, без обратной связи, бюджет K"),
    Variant("V3", "graph", "on", False, "MCP graph, с обратной связью, бюджет K (основной)"),
    Variant("V4", "flat", "on", False, "MCP flat JSON, с обратной связью, бюджет K"),
)}
