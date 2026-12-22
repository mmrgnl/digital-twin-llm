"""Ячейки, части, размещение файлов разбиения C: открытые части в derived/, test в closed_dir_c()."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ..paths import PUBLIC_CANON_C_DIR, PUBLIC_REF_C_DIR, closed_dir_c

PARTS = ("tune", "validation", "test")
OPEN_PARTS = ("tune", "validation")
QUOTAS = {"tune": 20, "validation": 20, "test": 40}
PATIENTS, DAYS, ROOMS = (10, 12, 14), (7, 14), (2, 3)
# задачи раскладываются по ячейкам по кругу; порядок подобран так, что неполный круг сбалансирован
CELLS: tuple[tuple[int, int, int], ...] = tuple(
    (PATIENTS[i % 3], DAYS[i % 2], ROOMS[(i % 4) // 2]) for i in range(12))
# открытые seed-ы: base + 100 * номер ячейки + номер попытки (отладка занимала 1000-1004 и 2000-2007)
OPEN_SEED_BASE = {"tune": 30_000, "validation": 40_000}


def cell_quota(part: str, cell: int, quotas: dict[str, int] = QUOTAS) -> int:
    n = quotas[part]
    return n // len(CELLS) + (cell < n % len(CELLS))


def cell_name(cell: int) -> str:
    patients, days, rooms = CELLS[cell]
    return f"p{patients}d{days:02d}r{rooms}"


@dataclass(frozen=True)
class Layout:
    public_canon: Path
    public_ref: Path
    closed: Path

    @classmethod
    def default(cls) -> "Layout":
        return cls(PUBLIC_CANON_C_DIR, PUBLIC_REF_C_DIR, closed_dir_c())

    def canon_path(self, part: str, unit_id: str) -> Path:
        return (self.closed / "canon" if part == "test" else self.public_canon) / f"{unit_id}.yaml"

    def ref_path(self, part: str, unit_id: str) -> Path:
        return (self.closed / "reference" if part == "test" else self.public_ref) / f"{unit_id}.json"

    def candidate_path(self, part: str, cell: int, k: int) -> Path:
        base = self.closed if part == "test" else self.public_ref
        return base / "candidates" / f"{part}_{cell_name(cell)}_{k:03d}.json"

    @property
    def salt_path(self) -> Path:
        return self.closed / "salt.json"

    @property
    def manifest_path(self) -> Path:
        return self.closed / "manifest.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data_sha256(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
