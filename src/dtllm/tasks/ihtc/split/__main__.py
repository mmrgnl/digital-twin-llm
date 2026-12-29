"""CLI разбиения C (все шаги возобновляемы).

  .venv/bin/python -m dtllm.tasks.ihtc.split build --parts tune validation
  .venv/bin/python -m dtllm.tasks.ihtc.split build --parts test        # один раз, только после проверки
  .venv/bin/python -m dtllm.tasks.ihtc.split summary                   # агрегаты по частям
  .venv/bin/python -m dtllm.tasks.ihtc.split finalize                  # manifest.json, split_C.yaml
  .venv/bin/python -m dtllm.tasks.ihtc.split verify                    # повторная проверка по файлам

Волна v2 (только test, 60 новых задач в <closed C>/v2/, split_C_v2.yaml): те же команды с `--wave v2`
(build, summary, finalize, verify; --parts не нужен).

Закрытая папка: DTLLM_CLOSED_DIR_C (по умолчанию ~/digital_twin_closed/C). Про test печатаются только агрегаты.
"""

import argparse
import json
import sys

from .layout import PARTS, WAVE_PARTS, WAVES, Layout
from .pipeline import aggregates, build, finalize, verify


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "summary", "finalize", "verify"])
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=None)
    ap.add_argument("--parallel", type=int, default=2, help="задач одновременно (у CP-SAT по 4 потока)")
    ap.add_argument("--wave", choices=WAVES, default="v1", help="v2: новая выборка test")
    a = ap.parse_args(argv)
    layout = Layout.default().for_wave(a.wave)
    if a.wave != "v1":
        if a.parts and set(a.parts) - set(WAVE_PARTS[a.wave]):
            ap.error("в волне v2 только --parts test")
        a.parts = list(WAVE_PARTS[a.wave])
    if a.command == "build":
        if not a.parts:
            ap.error("build требует --parts")
        build(layout, tuple(a.parts), parallel=a.parallel)
    elif a.command == "summary":
        print(json.dumps({p: aggregates(layout, p) for p in a.parts or PARTS}, ensure_ascii=False, indent=1))
    elif a.command == "finalize":
        print("sha256 манифеста:", finalize(layout))
    else:
        result = verify(layout, parts=tuple(a.parts or PARTS), parallel=a.parallel)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        ok = result["manifest_sha256_ok"] and not result["duplicates"] and not any(
            p["bad_files"] or p["failed"] for p in result["parts"].values())
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
