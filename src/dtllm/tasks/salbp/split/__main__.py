"""CLI B2: выбор, разбиение, копии, сводки, манифест.

  .venv/bin/python -m dtllm.tasks.salbp.split assign            # выбор и разбиение (печать, без файлов)
  .venv/bin/python -m dtllm.tasks.salbp.split seal              # эталоны/сводка/журналы test-оригиналов из derived/ в закрытую папку
  .venv/bin/python -m dtllm.tasks.salbp.split copies            # копии с фильтром + эталон CP-SAT
  .venv/bin/python -m dtllm.tasks.salbp.split summary           # сводки (для test печатаются только агрегаты)
  .venv/bin/python -m dtllm.tasks.salbp.split finalize          # manifest.json (закрытая папка), split_B.yaml
  .venv/bin/python -m dtllm.tasks.salbp.split rekey             # нейтральные ключи test-единиц в готовом split_B.yaml (манифест не меняется)

Закрытая папка: DTLLM_CLOSED_DIR_B (по умолчанию ~/digital_twin_closed/B); открытая часть: derived/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dtllm.tasks.salbp.split import pipeline
from dtllm.tasks.salbp.split.assign import PARTS
from dtllm.tasks.salbp.split.layout import Layout


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["assign", "seal", "copies", "summary", "finalize", "rekey"])
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--time-limit", type=float, default=pipeline.TIME_LIMIT)
    ap.add_argument("--max-attempts", type=int, default=pipeline.MAX_ATTEMPTS)
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    ap.add_argument("--units", nargs="+", default=None, help="только эти исходные экземпляры (для отладки)")
    ap.add_argument("--split-yaml", type=Path, default=None)
    a = ap.parse_args(argv)
    layout = Layout.default()
    if a.command == "rekey":
        print(json.dumps(pipeline.rekey_split_yaml(layout, a.split_yaml)))
        return 0
    units, asg = pipeline.make_selection(layout)
    if a.command == "assign":
        print(json.dumps({"draws": asg.draws, "seed": asg.seed, "parts": asg.parts,
                          "units": {p: [u["unit_id"] for u in units if asg.part_of(u["graph"]) == p] for p in PARTS}},
                         ensure_ascii=False, indent=1))
        return 0
    if a.command == "seal":
        print(json.dumps(pipeline.seal_originals(layout, units, asg)))
        return 0
    if a.command == "copies":
        return 1 if pipeline.run_copies(layout, units, asg, workers=a.workers, time_limit=a.time_limit,
                                        max_attempts=a.max_attempts, parts=tuple(a.parts),
                                        only=tuple(a.units) if a.units else None) else 0
    if a.command == "summary":
        print(json.dumps(pipeline.build_summaries(layout, units, asg), ensure_ascii=False, indent=1))
        return 0
    print("sha256 манифеста:", pipeline.finalize(layout, units, asg, split_yaml=a.split_yaml))
    return 0


if __name__ == "__main__":
    sys.exit(main())
