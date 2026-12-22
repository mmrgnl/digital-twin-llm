"""Два архива для коллеги: открытые производные файлы и закрытые данные (без результатов).

    python -m dtllm.runs_api.pack --dry-run          # только список каталогов и размеры
    python -m dtllm.runs_api.pack --out КАТАЛОГ      # open.tar.gz и closed.tar.gz, размеры и sha256

`open.tar.gz` распаковывается в корень репозитория (`derived/...` и два файла из `data/A_willems38_moncayo/`), `closed.tar.gz` в любую папку вне репозитория
(внутри `A/` с `A/v2/`, `B/`, `C/`). Никогда не входят: каталоги `runs` (результаты прогонов), `C/v2` (новая
нетронутая выборка), приватные seed-ы и соль (`seeds.json`, `salt.json`, `slots/`), служебные журналы (`logs/`)
и отбракованные кандидаты C: для прогонов они не нужны. Архивы никуда не отправляются; передаёт их владелец сам.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
from pathlib import Path

from dtllm.core.paths import DERIVED_DIR, REPO_ROOT, closed_dir
from dtllm.tasks.gsm.canon.load import INSTANCE_DESCRIPTION_XLSX
from dtllm.tasks.gsm.paths import WILLEMS_XLS
from dtllm.tasks.ihtc.paths import closed_dir_c
from dtllm.tasks.salbp.paths import closed_dir_b

OPEN_DIRS = ("canon", "reference", "experiments/gsm/baselines_tune", "experiments/salbp/baselines_tune",
             "experiments/ihtc/baselines_tune")
# два исходных файла семейства A: по ним загрузчик канона сверяет число стадий и дуг (лежат в data/, не в Git)
RAW_FILES = tuple(p.relative_to(REPO_ROOT).as_posix() for p in (INSTANCE_DESCRIPTION_XLSX, WILLEMS_XLS))
SKIP_NAMES = {"__pycache__", ".DS_Store", "seeds.json", "salt.json", "slots", "logs"}
SKIP_SUFFIXES = (".tmp",)


def excluded(family: str, parts: tuple[str, ...]) -> bool:
    """`parts` — путь внутри закрытой папки семейства или внутри derived/ (family = "")."""
    if set(parts) & SKIP_NAMES or parts[-1].endswith(SKIP_SUFFIXES):
        return True
    if family and "runs" in parts:
        return True
    return family == "C" and ("v2" in parts or "candidates" in parts)


def walk(root: Path, family: str = "") -> list[tuple[Path, tuple[str, ...]]]:
    out = []
    for path in sorted(root.rglob("*")):
        parts = path.relative_to(root).parts
        if path.is_file() and not path.is_symlink() and not excluded(family, parts):
            out.append((path, parts))
    return out


def plan(derived: Path, closed: dict[str, Path], repo: Path = REPO_ROOT) -> dict[str, list[tuple[Path, str]]]:
    """Имя архива -> список (файл, имя внутри архива). Нет каталога — ошибка."""
    open_files = []
    for rel in OPEN_DIRS:
        root = derived / rel
        if not root.is_dir():
            raise FileNotFoundError(f"нет каталога {root}")
        open_files += [(p, "/".join(("derived", rel, *parts))) for p, parts in walk(root)]
    for rel in RAW_FILES:
        if not (repo / rel).is_file():
            raise FileNotFoundError(f"нет файла {repo / rel}")
        open_files.append((repo / rel, rel))
    closed_files = []
    for family, root in closed.items():
        if not root.is_dir():
            raise FileNotFoundError(f"нет закрытой папки {family}: {root}")
        closed_files += [(p, "/".join((family, *parts))) for p, parts in walk(root, family)]
    return {"open": open_files, "closed": closed_files}


def directory_sizes(files: list[tuple[Path, str]]) -> dict[str, tuple[int, int]]:
    """Каталог внутри архива -> (файлов, байт)."""
    out: dict[str, tuple[int, int]] = {}
    for path, arc in files:
        key = arc.rsplit("/", 1)[0]
        n, size = out.get(key, (0, 0))
        out[key] = (n + 1, size + path.stat().st_size)
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_archive(target: Path, files: list[tuple[Path, str]]) -> None:
    with tarfile.open(target, "x:gz") as tar:
        for path, arc in files:
            tar.add(path, arcname=arc, recursive=False)
    target.chmod(0o600)


def main(argv: list[str] | None = None, *, derived: Path | None = None, closed: dict[str, Path] | None = None,
         repo: Path = REPO_ROOT) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, help="каталог для архивов (вне репозитория)")
    args = ap.parse_args(argv)
    if not args.dry_run and not args.out:
        ap.error("нужен --out КАТАЛОГ или --dry-run")
    closed = closed or {"A": closed_dir(), "B": closed_dir_b(), "C": closed_dir_c()}
    try:
        archives = plan(derived or DERIVED_DIR, closed, repo)
        for name, files in archives.items():
            total = sum(p.stat().st_size for p, _ in files)
            print(f"{name}.tar.gz: файлов {len(files)}, {total / 1e6:.1f} МБ до сжатия")
            for directory, (n, size) in sorted(directory_sizes(files).items()):
                print(f"  {directory}/  файлов {n}, {size / 1e3:.0f} КБ")
        if args.dry_run:
            print("dry-run: архивы не создавались.")
            return 0
        args.out.mkdir(parents=True, exist_ok=True)
        for name, files in archives.items():
            target = args.out / f"{name}.tar.gz"
            write_archive(target, files)
            print(f"{target}: {target.stat().st_size / 1e6:.1f} МБ, sha256 {sha256(target)}")
    except OSError as exc:
        print(f"pack: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
