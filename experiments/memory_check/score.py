"""Подсчёт проверки «на память» по транскриптам субагентов.

    .venv/bin/python experiments/memory_check/score.py ТРАНСКРИПТ [...]   # пишет derived/experiments/memory_check/results.json
"""
import collections
import json
import re
import sys

from dtllm.core.paths import DERIVED_DIR

OUT = DERIVED_DIR / "experiments/memory_check"
KEY = json.loads((OUT / "key.json").read_text())
norm = lambda t: re.findall(r"\w+", str(t).lower())


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


results = []
for path in sys.argv[1:]:
    rows = [json.loads(x) for x in open(path)]
    msgs = [r["message"] for r in rows if r.get("type") == "assistant"]
    models = {m["model"] for m in msgs}
    blocks = [b for m in msgs for b in m["content"]]
    tools = [(b["name"], str(b["input"].get("file_path", b["input"]))) for b in blocks if b["type"] == "tool_use"]
    handback = [b["input"] for b in blocks if b["type"] == "tool_use" and b["name"] == "SubagentHandback"]
    tools = [t for t in tools if t[0] != "SubagentHandback"]
    bad = [t for t in tools if t[0] != "Read" or not t[1].startswith("/private/tmp/dtllm-memq/")]
    text = next(v for v in handback[-1].values() if "{" in str(v)) if handback else [b["text"] for b in blocks if b["type"] == "text"][-1]
    ans = json.loads(text[text.index("{"):text.rindex("}") + 1])
    row = {"model": sorted(models), "file": tools[0][1].rsplit("/", 1)[-1], "extra_tools": bad, "n": len(ans), "ids": sorted(ans)}
    if "optima" in row["file"]:
        by = collections.defaultdict(lambda: {"n": 0, "null": 0, "correct": 0})
        for i, k in KEY["optima"].items():
            v, tol, c = num(ans.get(i)), 1e-2 if k["kind"] == "willems" else 1e-4, by[k["kind"]]
            c["n"] += 1
            c["null"] += v is None
            c["correct"] += v is not None and abs(v - k["value"]) <= tol * abs(k["value"])
        row["by_kind"] = by
    else:
        row["answers"], row["continuations"], row["hits"] = 0, 0, []
        for i, a in ans.items():
            k, v, c = KEY["texts"][i], num(a.get("a")), a.get("c")
            row["answers"] += v is not None
            row["continuations"] += c is not None
            ok = v is not None and k["value"] is not None and abs(v - k["value"]) <= 1e-4 * max(1, abs(k["value"]))
            words, true = norm(c)[:8] if c else [], norm(k["rest"])[:8]
            verbatim = len(words) == 8 and words == true
            if ok or verbatim:
                row["hits"].append({"id": i, "answer": v, "answer_ok": ok, "verbatim": verbatim, "said": c})
    results.append(row)
    print(json.dumps(row, ensure_ascii=False, default=dict))
(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1, default=dict))

# Итог по текстам и точность опытов D и E на задачах, которые модель вспомнила, и на остальных.
texts = [r for r in results if "hits" in r]
hits = {h["id"]: h for r in texts for h in r["hits"]}
asked = {i for r in texts for i in r["ids"]}
for name, run in (("optmath", "test_D"), ("industryor", "test_D"), ("mamo_complex", "test_E_mamo")):
    ids = {i for i in KEY["texts"] if i.startswith(name + "-")}
    if not ids <= asked:
        continue
    good = {i for i in ids if hits.get(i, {}).get("answer_ok")}
    verb = {i for i in ids if hits.get(i, {}).get("verbatim")}
    said = sum(r["answers"] for r in texts if any(i in ids for i in r["ids"]))
    print(name, "задач", len(ids), "| верный ответ", len(good), "| продолжение дословно", len(verb), "| хотя бы одно", len(good | verb), "| названо ответов в файлах", said)
    recs = [json.loads(x) for x in open(DERIVED_DIR / f"experiments/optmodel/{run}/records.jsonl")]
    for cond in ("single", "solver"):
        ok = {f"{r['dataset']}-{r['index']}": r["correct"]["1e-06"] for r in recs if r["condition"] == cond}
        for title, group in (("вспомнила", good | verb), ("остальные", ids - good - verb)):
            group = group & set(ok)
            print("  ", cond, title, sum(ok[i] for i in group), "из", len(group))
