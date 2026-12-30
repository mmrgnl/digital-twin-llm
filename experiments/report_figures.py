"""Рисунки отчёта NLP: пишет docs/nlp_report/figs/*.tex (TikZ).

    .venv/bin/python experiments/report_figures.py [chain line hospital sizes search_curves]

Примеры задач взяты только из частей для настройки. Для хода поиска в больнице нужна закрытая папка C (волна v2,
прогон test_C_v2, только чтение): печатаются и пишутся лишь средние по всем 60 задачам. Простые методы пересчитываются
с теми же seed-ами, и итог каждого запуска сверяется с записью прогона.
"""
import collections
import json
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from dtllm.core.paths import DERIVED_DIR, REPO_ROOT
from dtllm.tasks.ihtc.runs.baselines import tuned_params
from dtllm.tasks.ihtc.runs.units import RunContext, list_run_units
from dtllm.tasks.ihtc.search import run_method
from dtllm.tasks.ihtc.units import load_unit
from dtllm.tasks.salbp.units import list_units as salbp_units

OUT = REPO_ROOT / "docs/nlp_report/figs"
TUNE = DERIVED_DIR / "experiments/ihtc/baselines_tune/2026-12-22_k30"
RUN = "test_C_v2"
K = 30


def write(name, lines):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.tex").write_text("% создано experiments/report_figures.py\n" + "\n".join(lines) + "\n", encoding="utf-8")


def chain():
    doc = yaml.safe_load((REPO_ROOT / "canon/A/chain_03.yaml").read_text())
    ref = json.loads((DERIVED_DIR / "reference/A/exact_joint/moncayo/chain_03.json").read_text())
    cols = [["Part_0001", "Part_0002", "Part_0003", "Part_0004"], ["Manuf_0001", "Manuf_0002", "Part_0005"],
            ["Trans_0001", "Trans_0004", "Trans_0002", "Trans_0003"], ["Manuf_0003", "Dist_0001", "Manuf_0004"],
            ["Dist_0002", "Dist_0003", "Dist_0004"]]
    ru = {"Part": "П", "Manuf": "С", "Trans": "Т", "Dist": "К"}
    out = [r"\begin{tikzpicture}[font=\scriptsize,s/.style={draw,circle,minimum size=7mm,inner sep=0pt},"
           r"h/.style={s,fill=orange!55},a/.style={-{Latex[length=1.6mm]},gray!80!black}]"]
    times = {s["id"]: s["stage_time"] for s in doc["stages"]}
    held = []
    for x, col in enumerate(cols):
        for i, sid in enumerate(col):
            tau = ref["SI"][sid] + times[sid] - ref["S"][sid]
            hold = tau >= 1
            held.append(hold)
            kind, num = sid.split("_")
            out.append(rf"\node[{'h' if hold else 's'}] ({sid.replace('_', '')}) at ({1.45 * x:.2f},{1.15 * ((len(col) - 1) / 2 - i):.3f}) "
                       rf"{{{ru[kind]}{int(num)}}};")
    out += [rf"\draw[a] ({a['source'].replace('_', '')}) -- ({a['target'].replace('_', '')});" for a in doc["arcs"]]
    write("chain", out + [r"\end{tikzpicture}"])
    print("цепь 3: стадий", len(held), "с запасом", sum(held), "рёбер", len(doc["arcs"]))


def line():
    unit = next(u for u in salbp_units(("tune",)) if u.unit_id == "kilbrid_c92")
    ref = json.loads(next((DERIVED_DIR / "reference/B/exact").rglob("kilbrid_c92.json")).read_text())
    doc = yaml.safe_load(unit.canon_path.read_text())
    cycle, load = doc["cycle_time"], collections.Counter()
    out = [r"\begin{tikzpicture}[font=\scriptsize,x=0.82cm,y=0.036cm]"]
    for t, s in zip(doc["tasks"], ref["assignment"]):
        a, load[s] = load[s], load[s] + t["time"]
        label = t["id"] if t["time"] >= 7 else ""
        out.append(rf"\draw[fill=blue!{18 + 14 * (t['id'] % 3)}] ({s - .4:.1f},{a}) rectangle ({s + .4:.1f},{load[s]}) node[midway] {{{label}}};")
    n = ref["n_stations"]
    assert max(load.values()) <= cycle and len(load) == n == unit.m_star
    out.append(rf"\draw[red!75!black,dashed,thick] (0.4,{cycle}) -- ({n + .6},{cycle}) node[above left,inner sep=2pt] {{такт {cycle}}};")
    out += [rf"\node at ({s},-7) {{{s}}};" for s in range(1, n + 1)]
    out.append(rf"\node at ({(n + 1) / 2},-17) {{станция}};")
    write("line", out + [r"\end{tikzpicture}"])
    print("линия: операций", len(doc["tasks"]), "станций", n, "загрузка", dict(sorted(load.items())))


def hospital():
    unit = load_unit("tune-p10d07r3-30600")
    inst = unit.load()
    ref = json.loads(unit.reference_path.read_text())
    out = [r"\begin{tikzpicture}[font=\scriptsize,x=0.82cm,y=0.42cm]"]
    for block, (key, title) in enumerate((("start_patients", f"Готовый старт: штраф {unit.start_cost}"),
                                          ("optimal_patients", f"Доказанный оптимум: штраф {unit.optimum}"))):
        x0 = block * (inst.days + 1.9)
        plan = {p["id"]: p for p in ref[key] if p.get("admission_day") not in (None, "none")}
        out.append(rf"\node[anchor=west,font=\small] at ({x0},1.1) {{{title}}};")
        y = 0
        for r, room in enumerate(inst.room_ids):
            stays = []
            for o in inst.occupants:
                if o.room == r:
                    stays.append((0, min(o.los, inst.days), "", o.gender, True))
            for p in inst.patients:
                if p.id in plan and plan[p.id]["room"] == room:
                    d = plan[p.id]["admission_day"]
                    stays.append((d, min(d + p.los, inst.days), p.id[1:], p.gender, False))
            lanes = [0] * inst.capacity[r]
            top = y
            for d, e, name, g, occ in sorted(stays, key=lambda s: (s[0], -s[1])):
                lane = next(i for i, free in enumerate(lanes) if free <= d)
                lanes[lane] = e
                fill = "gray!25" if occ else ("blue!30" if g == "A" else "orange!45")
                out.append(rf"\draw[fill={fill}] ({x0 + d + .04:.2f},{-(top + lane) - .08:.2f}) rectangle ({x0 + e - .04:.2f},{-(top + lane) - .92:.2f}) "
                           rf"node[midway] {{{name}}};")
            y += inst.capacity[r]
            out.append(rf"\draw[gray] ({x0},{-y}) -- ({x0 + inst.days},{-y});")
            out.append(rf"\node[anchor=east] at ({x0},{-(top + y) / 2}) {{палата {r + 1}}};")
            y += 0.25
        out.append(rf"\draw[gray] ({x0},0) -- ({x0 + inst.days},0);")
        out += [rf"\node at ({x0 + d + .5},{-y - .35}) {{{d + 1}}};" for d in range(inst.days)]
        out.append(rf"\node at ({x0 + inst.days / 2},{-y - 1.25}) {{день}};")
        missing = [p.id[1:] for p in inst.patients if p.id not in plan]
        print(key, "не приняты:", missing, "вместимость", inst.capacity, "жильцов", len(inst.occupants))
    write("hospital", out + [r"\end{tikzpicture}"])


def _baselines(args):
    """Все запуски одной задачи с общим кэшем оценок (как в dtllm.tasks.ihtc.runs.baselines)."""
    unit, runs = args
    inst, start, cache, out = unit.load(), unit.start(), {}, []
    for method, params, seed in runs:
        r = run_method(inst, method, K, seed=seed, params=params, key=unit.unit_id, start=start, cache=cache)
        out.append((unit.unit_id, method, seed, r.best_cost, r.history))
    return out


def curve(costs, start, optimum):
    """Разрыв после 0..K оценок; если оценок меньше K, держится последнее значение."""
    best, out = start, [start]
    for c in costs[:K]:
        best = min(best, c) if c is not None else best
        out.append(best)
    out += [best] * (K + 1 - len(out))
    return [100 * min((x - optimum) / optimum, 1.0) for x in out]  # разрыв ограничен 100%, как в метрике


def search_curves():
    ctx = RunContext.default().for_wave("v2")
    units = {u.unit_id: u for u in list_run_units("test", ctx)}
    run = ctx.layout.manifest_path.parent / "runs" / RUN
    rows = [json.loads(x) for x in (run / "records.jsonl").open()]
    diff = collections.defaultdict(list)
    curves = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        costs = []
        for x in map(json.loads, (run / "logs" / f"{r['episode']}.jsonl").open()):
            if x.get("tool") in ("evaluate", "evaluate_batch"):  # отклонённая правка тоже расходует оценку
                res = x["result"]
                costs += [c.get("cost") if c.get("feasible") else None for c in res.get("results", [res])]
        assert len(costs) == r["evaluations_used"], (len(costs), r["evaluations_used"])
        u = units[r["unit"]]
        c = curve(costs, u.start_cost, u.optimum)
        diff[r["agent_model"]].append(100 * r["s_gap"] - c[-1])  # больше 0: сдано не лучшее из найденных
        assert diff[r["agent_model"]][-1] > -1e-6
        curves[r["agent_model"]][r["unit"]].append(c)
    print("сдано не лучшее из найденных:", {m: (sum(x > 1e-6 for x in v), round(st.mean(v), 3)) for m, v in diff.items()})
    base = {(b["unit"], b["method"], b["seed"]): b["cost"] for b in map(json.loads, (run / "baseline_records.jsonl").open())}
    jobs = collections.defaultdict(list)
    for u, m, s in base:
        if m != "local_search":  # на рисунке его нет
            jobs[u].append((m, tuned_params(TUNE, m, K), s))
    with ProcessPoolExecutor(6) as pool:
        for rows in pool.map(_baselines, [(units[u], runs) for u, runs in jobs.items()]):
            for u, m, s, cost, hist in rows:
                assert cost == base[u, m, s], "итог простого метода не совпал с записью"
                curves[m][u].append(curve(hist, units[u].start_cost, units[u].optimum))
    style = {"opus": ("Opus~5.6", "blue!65!black,very thick"), "sonnet": ("Sonnet~5.5", "orange!90!black,very thick"),
             "random_greedy": ("случайное жадное", "black,thick,densely dashed"), "random_search": ("случайный поиск", "gray,thick,dashed"),
             "simulated_annealing": ("имитация отжига", "gray,thick,dotted")}
    out = [r"\begin{tikzpicture}", r"\begin{axis}[width=0.8\linewidth,height=6.2cm,xmin=0,xmax=30,ymin=0,ymax=32,xlabel={потрачено оценок},"
           r"no markers,ylabel={средний разрыв до оптимума, \%},axis x line*=bottom,axis y line*=left,ymajorgrids,grid style={gray!20},font=\small,clip=false]"]
    for m, (name, sty) in style.items():
        key = next(k for k in curves if k == m or k.startswith(m))
        per = [[st.mean(v) for v in zip(*cs)] for cs in curves[key].values()]
        mean = [st.mean(v) for v in zip(*per)]
        print(m, "задач", len(per), "разрыв после 0/1/5/10/20/30:", [round(mean[i], 1) for i in (0, 1, 5, 10, 20, 30)])
        out.append(rf"\addplot[{sty}] coordinates {{" + "".join(f"({i},{v:.2f})" for i, v in enumerate(mean))
                   + rf"}} node[right,font=\footnotesize,black] {{{name}}};")
    write("search", out + [r"\end{axis}", r"\end{tikzpicture}"])


def sizes():
    split = yaml.safe_load((REPO_ROOT / "experiments/gsm/split_A.yaml").read_text())["parts"]
    out = [r"\begin{tikzpicture}", r"\begin{axis}[width=0.72\linewidth,height=5.6cm,xmode=log,ymode=log,xlabel={стадий},ylabel={рёбер},"
           r"axis x line*=bottom,axis y line*=left,grid=major,grid style={gray!20},font=\small,"
           r"legend style={draw=none,font=\footnotesize,at={(1.02,0.98)},anchor=north west,cells={anchor=west}}]"]
    names = {"tune": ("настройка", "blue!65!black,mark=*"), "validation": ("валидация", "orange!90!black,mark=square*"),
             "control": ("контроль", "gray,mark=diamond*"), "test": ("тест", "black,mark=o")}
    for part, (name, sty) in names.items():
        pts = [(len(d["stages"]), len(d["arcs"])) for d in
               (yaml.load((REPO_ROOT / f"canon/A/chain_{c}.yaml").read_text(), yaml.CSafeLoader) for c in split[part])]
        out.append(rf"\addplot[only marks,{sty}] coordinates {{" + "".join(f"({a},{b})" for a, b in pts) + "};")
        out.append(rf"\addlegendentry{{{name}, {len(pts)}}}")
    write("sizes", out + [r"\end{axis}", r"\end{tikzpicture}"])


if __name__ == "__main__":
    figures = {f.__name__: f for f in (chain, line, hospital, sizes, search_curves)}
    for name in sys.argv[1:] or figures:
        figures[name]()
