"""CLI этапа 4.

  .venv/bin/python -m dtllm.tasks.gsm.split assign            # распределение (печать, без файлов)
  .venv/bin/python -m dtllm.tasks.gsm.split copies            # копии с фильтром + эталон moncayo
  .venv/bin/python -m dtllm.tasks.gsm.split references        # эталон corrected
  .venv/bin/python -m dtllm.tasks.gsm.split summary           # сводки (для test печатаются только агрегаты)
  .venv/bin/python -m dtllm.tasks.gsm.split finalize          # manifest.json, split_A.yaml

Волна A-v2: добавить `--wave v2` к любой команде (только часть test; закрытая папка <closed>/v2/;
публичный файл experiments/gsm/split_A_v2.yaml). Файлы A-v1 не изменяются.

Закрытая папка: DTLLM_CLOSED_DIR (по умолчанию ~/digital_twin_closed/A); открытая часть: --derived-dir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dtllm.tasks.gsm.paths import DERIVED_DIR
from dtllm.tasks.gsm.split import pipeline
from dtllm.tasks.gsm.split.assign import PARTS
from dtllm.tasks.gsm.split.layout import WAVES, WAVE_V1, Layout


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["assign", "copies", "references", "summary", "finalize"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--time-limit", type=float, default=pipeline.TIME_LIMIT)
    ap.add_argument("--max-attempts", type=int, default=pipeline.MAX_ATTEMPTS)
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    ap.add_argument("--chains", nargs="+", default=None, help="только эти исходные цепи (для отладки)")
    ap.add_argument("--derived-dir", type=Path, default=DERIVED_DIR)
    ap.add_argument("--split-yaml", type=Path, default=None)
    ap.add_argument("--wave", choices=WAVES, default=WAVE_V1, help="волна копий: v1 (A-v1) | v2 (A-v2, только test)")
    a = ap.parse_args(argv)
    layout = Layout.for_wave(a.wave, a.derived_dir)
    asg = pipeline.make_assignment(layout)
    parts = tuple(a.parts)
    if a.wave != WAVE_V1:
        if a.command in ("copies", "references", "summary") and set(parts) - {"test"} and "--parts" in (argv or sys.argv):
            ap.error("в волне v2 доступна только часть test")
        parts = ("test",)
    if a.command == "assign":
        print(json.dumps({"draw": asg.draw, "seed": asg.seed, "parts": asg.parts}, ensure_ascii=False))
        return 0
    if a.command == "copies":
        return 1 if pipeline.run_copies(layout, asg, workers=a.workers, time_limit=a.time_limit,
                                        max_attempts=a.max_attempts, parts=parts,
                                        chains=tuple(a.chains) if a.chains else None) else 0
    if a.command == "references":
        return 1 if pipeline.run_references(layout, asg, workers=a.workers, time_limit=a.time_limit,
                                            parts=parts, chains=tuple(a.chains) if a.chains else None) else 0
    if a.command == "summary":
        print(json.dumps(pipeline.build_summaries(layout, asg), ensure_ascii=False, indent=1))
        return 0
    digest = pipeline.finalize(layout, asg, split_yaml=a.split_yaml)
    print("sha256 манифеста:", digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
