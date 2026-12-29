"""Аудит транскриптов субагентов C: правило v3 (или v2) из семейства A, применённое к прогонам C.

    .venv/bin/python -m dtllm.tasks.ihtc.runs.audit --transcripts DIR --run-id ID \\
        [--call-prefix /private/tmp/dtllm-agent/epc] [--rule v3] [--out audit.json]

Правила разбора команд не менялись и заданы в `dtllm.tasks.gsm.runs.audit`; здесь только каталог прогона и
манифест C. Отчёт: `derived/experiments/ihtc/<run_id>/<out>` (только токены и номера эпизодов, без единиц);
читает `runs.collect`. У test в открытом отчёте только категории нарушений: тексты вызовов (агент может
назвать в них стоимость) пишутся в закрытую папку, `<closed>/runs/<run_id>/<out>`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from dtllm.tasks.gsm.runs.audit import DATA, FORM, RULES, audit_transcript
from dtllm.tasks.gsm.runs.prompt import DEFAULT_PYTHON, call_command

from .plan import RunDirs
from .units import RunContext


def audit(transcripts: Path, run_id: str, *, ctx: RunContext | None = None, python_cmd: str | None = None,
          call_prefix: str | None = None, out_name: str = "audit.json", rule: str = "v3") -> dict:
    if rule not in RULES:
        raise ValueError(f"правило аудита: одно из {RULES}")
    ctx = ctx or RunContext.default()
    run_dir = ctx.run_dir(run_id)
    manifest = json.loads((run_dir / "episodes.json").read_text(encoding="utf-8"))
    ctx = ctx.for_wave(manifest.get("wave", "v1"))
    tokens = {e["token"]: e["episode"] for e in manifest["episodes"]}
    py = python_cmd or manifest.get("python") or DEFAULT_PYTHON
    if call_prefix:
        prefixes = {t: f"{call_prefix} {t}" for t in tokens}
    else:
        prefixes = {t: call_command(t, python_cmd=py, socket=manifest.get("socket")) for t in tokens}
    files = sorted(Path(transcripts).rglob("agent-*.jsonl"))
    results = [audit_transcript(f, set(tokens), prefixes, rule) for f in files]
    invalid: dict[str, list[dict]] = {}
    form: dict[str, list[dict]] = {}
    for r in results:
        if r["status"] == "invalid":
            invalid[r["own_token"]] = r["violations"]
        elif r["status"] == "form":
            form[r["own_token"]] = r["violations"]
    seen = {r["own_token"] for r in results if r["own_token"]}
    form_kinds = Counter(v["category"] for vs in form.values() for v in vs)
    data_kinds = Counter(v["category"] for vs in invalid.values() for v in vs if v["audit_category"] == DATA)
    report = {
        "run_id": run_id, "family": "C", "rule": rule + ": data_access (недействителен) и form (действителен, считается)",
        "call_prefix": call_prefix,
        "transcripts": [{k: v for k, v in r.items() if k != "violations"} | {
            "episode": tokens.get(r["own_token"]), "violations_total": len(r["violations"]),
            "violations_form": sum(v["audit_category"] == FORM for v in r["violations"]),
            "violations_data": sum(v["audit_category"] == DATA for v in r["violations"])} for r in results],
        "invalid_tokens": invalid, "form_tokens": form,
        "counts": {"episodes_matched": len(seen), "invalid_data_access": len(invalid), "form_only": len(form),
                   "ok": sum(1 for r in results if r["status"] == "ok"),
                   "data_access_kinds": dict(data_kinds), "form_kinds": dict(form_kinds)},
        "unmatched_transcripts": [r["transcript"] for r in results if r["status"] in ("unmatched", "ambiguous")],
        "episodes_without_transcript": sorted(tokens[t] for t in tokens if t not in seen),
    }
    public = report
    if manifest.get("test"):
        private = RunDirs.of(ctx, run_id, True).private / out_name
        private.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        private.chmod(0o600)
        public = report | {key: {t: [{k: v[k] for k in ("category", "audit_category")} for v in vs]
                                 for t, vs in report[key].items()} for key in ("invalid_tokens", "form_tokens")}
    (run_dir / out_name).write_text(json.dumps(public, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None, ctx: RunContext | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcripts", required=True, type=Path)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--python", default=None, help="интерпретатор из промпта (по умолчанию как у prompt)")
    ap.add_argument("--call-prefix", default=None,
                    help="точный префикс команды агента без токена (нейтральная обёртка); перекрывает --python и сокет")
    ap.add_argument("--rule", default="v3", choices=RULES, help="правило аудита: v3 (по умолчанию для C) или v2")
    ap.add_argument("--out", default="audit.json", help="имя файла отчёта в каталоге прогона")
    args = ap.parse_args(argv)
    if "/" in args.out:
        print("audit: --out это имя файла в каталоге прогона.", file=sys.stderr)
        return 1
    try:
        report = audit(args.transcripts, args.run_id, ctx=ctx, python_cmd=args.python, call_prefix=args.call_prefix,
                       out_name=args.out, rule=args.rule)
    except (OSError, ValueError, KeyError) as exc:
        print(f"audit: {exc}", file=sys.stderr)
        return 1
    c = report["counts"]
    print(f"транскриптов {len(report['transcripts'])}, недействительных (доступ к данным) {c['invalid_data_access']}, "
          f"только форма {c['form_only']}, без нарушений {c['ok']}, без сопоставления {len(report['unmatched_transcripts'])}, "
          f"эпизодов без транскрипта {len(report['episodes_without_transcript'])}")
    for token, violations in report["invalid_tokens"].items():
        print(f"  недействителен ...{token[-4:]}: " + ", ".join(sorted({v["category"] for v in violations if v["audit_category"] == DATA})))
    for token, violations in report["form_tokens"].items():
        print(f"  форма ...{token[-4:]}: " + ", ".join(sorted({v["category"] for v in violations})))
    if len(report["transcripts"]) == len(report["unmatched_transcripts"]):
        print("audit: ни один транскрипт не сопоставлен с эпизодом, проверьте --transcripts и --run-id.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
