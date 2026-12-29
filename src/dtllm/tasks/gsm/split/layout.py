"""Размещение файлов этапа 4: открытая часть в derived/, закрытая (test) в closed_dir()."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from dtllm.tasks.gsm.paths import CANON_A_DIR, DERIVED_DIR, closed_dir


WAVE_V1 = "v1"
WAVES = (WAVE_V1, "v2")


@dataclass(frozen=True)
class Layout:
    """Размещение файлов. `wave` v1 (по умолчанию): как в A-v1. Волна v2 (A-v2): только test, и всё его
    закрытое содержимое в подкаталоге `<closed>/v2/`; открытые части (tune, validation, control) в волне v2
    недоступны (ValueError), чтобы случайно не затронуть файлы A-v1."""
    derived: Path
    closed: Path
    wave: str = WAVE_V1

    @classmethod
    def default(cls) -> "Layout":
        return cls(DERIVED_DIR, closed_dir())

    @classmethod
    def for_wave(cls, wave: str = WAVE_V1, derived: Path | None = None) -> "Layout":
        """Размещение волны: v1 как `default`, иначе закрытая папка волны `closed_dir()/wave`."""
        if wave not in WAVES:
            raise ValueError(f"волна: одна из {WAVES}")
        base = closed_dir()
        return cls(derived or DERIVED_DIR, base if wave == WAVE_V1 else base / wave, wave)

    def _check_part(self, part: str) -> None:
        if self.wave != WAVE_V1 and part != "test":
            raise ValueError(f"волна {self.wave}: доступна только часть test (получено {part!r})")

    # открытые части: tune / validation / control
    @property
    def public_canon(self) -> Path:
        return self.derived / "canon" / "A_perturbed"

    @property
    def public_ref(self) -> Path:
        return self.derived / "reference" / "A" / "exact_perturbed"

    @property
    def originals_ref(self) -> Path:
        return self.derived / "reference" / "A"

    def canon_dir(self, part: str) -> Path:
        self._check_part(part)
        return self.closed / "canon" if part == "test" else self.public_canon

    def slots_dir(self, part: str) -> Path:
        self._check_part(part)
        return self.closed / "slots" if part == "test" else self.public_canon / "slots"

    def ref_path(self, part: str, model: str, copy_id: str) -> Path:
        self._check_part(part)
        base = self.closed / "reference" if part == "test" else self.public_ref
        return base / model / f"{copy_id}.json"

    def canon_path(self, part: str, copy_id: str) -> Path:
        return self.canon_dir(part) / f"{copy_id}.yaml"

    def slot_path(self, part: str, slot_key: str) -> Path:
        return self.slots_dir(part) / f"{slot_key}.json"

    @property
    def seeds_path(self) -> Path:
        return self.closed / "seeds.json"


def slot_key(part: str, parent: str, k: int) -> str:
    return f"{part}_{parent}_{k}"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_original_dict(chain_id: str) -> dict:
    return yaml.safe_load((CANON_A_DIR / f"chain_{chain_id}.yaml").read_text(encoding="utf-8"))


def load_originals_summary(layout: Layout | None = None) -> tuple[dict[str, int], dict[str, bool]]:
    """n_stages и h2_selected оригиналов из derived/reference/A/exact_summary.csv."""
    layout = layout or Layout.default()
    path = layout.originals_ref / "exact_summary.csv"
    n, h2 = {}, {}
    with path.open() as f:
        for r in csv.DictReader(f):
            n[r["chain"]] = int(r["n_stages"])
            h2[r["chain"]] = r["h2_selected"] == "True"
    return n, h2
