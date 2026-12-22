"""Где брать единицы прогонов C: раскладка разбиения, корень derived/ и split_C.yaml (сами единицы в `..units`).

Эталоны части test читаются только из закрытой папки и только модулями оркестратора (collect, baselines,
analysis_report); агенту они недоступны.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from dtllm.core.paths import DERIVED_DIR
from dtllm.tasks.ihtc.paths import SPLIT_C_YAML
from dtllm.tasks.ihtc.split.layout import Layout, sha256_file
from dtllm.tasks.ihtc.units import Unit, list_units

PARTS = ("tune", "validation", "test")


@dataclass(frozen=True)
class RunContext:
    layout: Layout
    derived: Path = DERIVED_DIR
    split_yaml: Path = SPLIT_C_YAML

    @classmethod
    def default(cls) -> "RunContext":
        return cls(Layout.default())

    def for_wave(self, wave: str) -> "RunContext":
        """Контекст волны test: v2 это <closed C>/v2/ и split_C_v2.yaml рядом с split_C.yaml."""
        if wave == (self.layout.wave if self.layout else "v1"):
            return self
        return RunContext(self.layout.for_wave(wave), self.derived,
                          self.split_yaml.with_name(f"split_C_{wave}.yaml"))

    def run_dir(self, run_id: str) -> Path:
        return self.derived / "experiments" / "ihtc" / run_id


def list_run_units(part: str, ctx: RunContext | None = None) -> list[Unit]:
    ctx = ctx or RunContext.default()
    if part not in PARTS:
        raise ValueError(f"часть разбиения: одна из {PARTS}")
    if not ctx.split_yaml.exists():
        raise ValueError(f"нет {ctx.split_yaml}: разбиение C ещё не построено (dtllm.tasks.ihtc.split)")
    return list_units((part,), ctx.split_yaml, ctx.layout)


def split_hashes(ctx: RunContext, is_test: bool) -> dict:
    """sha256 разбиения; у test ещё проверяется, что манифест закрытой папки тот, что записан в split_C.yaml."""
    out = {"split_sha256": sha256_file(ctx.split_yaml)}
    if is_test:
        expected = yaml.safe_load(ctx.split_yaml.read_text(encoding="utf-8")).get("manifest_sha256")
        if sha256_file(ctx.layout.manifest_path) != expected:
            raise ValueError("манифест test не совпадает с manifest_sha256 в split_C.yaml")
        out["manifest_sha256"] = expected
    return out
