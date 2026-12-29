"""Размещение файлов B2: открытая часть (tune, validation) в derived/, закрытая (test) в closed_dir_b()."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from dtllm.tasks.salbp.paths import (
    CANON_B_DIR, PUBLIC_CANON_B_DIR, PUBLIC_REF_B_DIR, REFERENCE_B_DIR, closed_dir_b,
)


@dataclass(frozen=True)
class Layout:
    """`public_canon`/`public_ref` — открытые копии и их эталоны (вне git); `closed` — закрытая папка B."""

    public_canon: Path
    public_ref: Path
    closed: Path
    originals_ref: Path = REFERENCE_B_DIR

    @classmethod
    def default(cls) -> "Layout":
        return cls(PUBLIC_CANON_B_DIR, PUBLIC_REF_B_DIR, closed_dir_b())

    def canon_dir(self, part: str) -> Path:
        return self.closed / "canon" if part == "test" else self.public_canon

    def canon_path(self, part: str, copy_id: str) -> Path:
        return self.canon_dir(part) / f"{copy_id}.yaml"

    def slot_path(self, part: str, key: str) -> Path:
        base = self.closed / "slots" if part == "test" else self.public_canon / "slots"
        return base / f"{key}.json"

    def ref_path(self, part: str, copy_id: str) -> Path:
        base = self.closed / "reference" if part == "test" else self.public_ref
        return base / f"{copy_id}.json"

    def original_ref_path(self, set_name: str, instance_id: str) -> Path:
        """Эталон оригинала: открытый, а у test-графов после `seal` в закрытой папке."""
        pub = self.originals_ref / "exact" / set_name / f"{instance_id}.json"
        return pub if pub.exists() else self.closed_originals / "exact" / set_name / f"{instance_id}.json"

    @property
    def closed_originals(self) -> Path:
        """Эталоны, сводка и журналы test-оригиналов (вынесены из derived/ командой `seal`)."""
        return self.closed / "originals_ref"

    @property
    def closed_summary_path(self) -> Path:
        return self.closed_originals / "exact_summary.csv"

    @property
    def seeds_path(self) -> Path:
        return self.closed / "seeds.json"

    @property
    def manifest_path(self) -> Path:
        return self.closed / "manifest.json"

    @property
    def public_ids_path(self) -> Path:
        """Соответствие «нейтральный публичный id -> единица» для test (только закрытая папка)."""
        return self.closed / "public_ids.json"


def slot_key(part: str, unit_id: str, k: int) -> str:
    return f"{part}_{unit_id}_{k}"


def original_canon_path(set_name: str, instance_id: str) -> Path:
    return CANON_B_DIR / set_name / f"{instance_id}.yaml"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
