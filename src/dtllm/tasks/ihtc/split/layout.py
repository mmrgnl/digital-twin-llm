"""Ячейки, части, размещение файлов разбиения C: открытые части в derived/, test в closed_dir_c()."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ..paths import PUBLIC_CANON_C_DIR, PUBLIC_REF_C_DIR, closed_dir_c

PARTS = ("tune", "validation", "test")
OPEN_PARTS = ("tune", "validation")
QUOTAS = {"tune": 20, "validation": 20, "test": 40}
# волны test: v1 это разбиение C (все три части), v2 это новые задачи только test для повтора теста
WAVES = ("v1", "v2")
WAVE_PARTS = {"v1": PARTS, "v2": ("test",)}
WAVE_QUOTAS = {"v1": QUOTAS, "v2": {"test": 60}}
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
    wave: str = "v1"

    @classmethod
    def default(cls) -> "Layout":
        return cls(PUBLIC_CANON_C_DIR, PUBLIC_REF_C_DIR, closed_dir_c())

    def for_wave(self, wave: str) -> "Layout":
        """Раскладка волны: v2 живёт в подпапке v2 закрытой папки v1. Повторный вызов ничего не меняет."""
        if wave == self.wave:
            return self
        if wave not in WAVES or self.wave != "v1":
            raise ValueError(f"волна {wave!r} из раскладки {self.wave}: допустимы {WAVES}, переход только из v1")
        return Layout(self.public_canon, self.public_ref, self.closed / wave, wave)

    def base(self) -> "Layout":
        """Раскладка волны v1 (для поиска дубликатов)."""
        if self.wave == "v1":
            return self
        return Layout(self.public_canon, self.public_ref, self.closed.parent)

    def _check_part(self, part: str) -> None:
        if part not in WAVE_PARTS[self.wave]:
            raise ValueError(f"в волне {self.wave} нет части {part!r}")

    def canon_path(self, part: str, unit_id: str) -> Path:
        self._check_part(part)
        return (self.closed / "canon" if part == "test" else self.public_canon) / f"{unit_id}.yaml"

    def ref_path(self, part: str, unit_id: str) -> Path:
        self._check_part(part)
        return (self.closed / "reference" if part == "test" else self.public_ref) / f"{unit_id}.json"

    def candidate_path(self, part: str, cell: int, k: int) -> Path:
        self._check_part(part)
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
