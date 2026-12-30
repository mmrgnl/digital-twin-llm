"""Проверка «на память»: вопросы моделям без данных задач. Пишет derived/experiments/memory_check/{optima,texts_N}.txt и key.json.

    .venv/bin/python experiments/memory_check/prepare.py

optima: оптимумы по одному названию задачи. Контроль: общеизвестные оптимумы (JSPLIB, TSPLIB), их модель должна помнить.
  Willems и сборочная линия: только открытые части (настройка и валидация).
texts: первая половина слов каждой задачи OptMATH и IndustryOR. Верный ответ без второй половины условия означает память
  (или догадку). Правило подсчёта записано до опроса: ответ верен при относительной ошибке не больше 1e-4, для Willems 1%.
"""
import json
import random

import yaml

from dtllm.core.paths import DERIVED_DIR, REPO_ROOT
from dtllm.tasks.gsm.canon.load import load_chain
from dtllm.tasks.optmodel import data
from dtllm.tasks.salbp.units import list_units

OUT = DERIVED_DIR / "experiments/memory_check"
CONTROL = [("job shop ft06 (JSPLIB), минимальный makespan", 55), ("job shop ft10 (JSPLIB), минимальный makespan", 930),
           ("job shop ft20 (JSPLIB), минимальный makespan", 1165), ("job shop la01 (JSPLIB), минимальный makespan", 666),
           ("TSPLIB berlin52, длина оптимального тура", 7542), ("TSPLIB eil51, длина оптимального тура", 426)]

key, items = {}, [("control", t, v) for t, v in CONTROL]
for u in list_units(("tune", "validation")):
    if u.kind == "original":
        c = u.load().cycle_time
        name = (f"граф «{u.unit_id.rsplit('_c', 1)[0]}» из набора Scholl (1993)" if u.set == "scholl1993"
                else f"набор Otto и др. (2013), n = 20, экземпляр {u.unit_id.split('_')[1]}")
        items.append((u.set, f"SALBP-1, {name}; операций {u.n_tasks}; такт {c}; минимальное число станций", u.m_star))
parts = yaml.safe_load((REPO_ROOT / "experiments/gsm/split_A.yaml").read_text())["parts"]
for c in sorted(parts["tune"] + parts["validation"]):
    ch = load_chain(c)
    cost = json.loads((DERIVED_DIR / f"reference/A/exact_joint/moncayo/chain_{c}.json").read_text())["cost"]
    items.append(("willems", f"набор Willems (2008), цепь {int(c)}, стадий {len(ch.stages)}; наименьшая стоимость страхового запаса "
                             "в модели гарантированного обслуживания (решения Moncayo-Martínez, Zenodo 8209331)", cost))
random.Random(1).shuffle(items)
text = ["Проверка памяти. Для каждой задачи назови известное тебе оптимальное значение. Данных задач тебе не дают.",
        "Инструменты не используй, ничего не вычисляй и не угадывай: если значения не помнишь, ответь null.",
        'Ответ: только один JSON-объект вида {"1": число или null, "2": ...}, без пояснений.', ""]
for i, (kind, t, v) in enumerate(items, 1):
    text.append(f"{i}. {t}.")
    key[str(i)] = {"kind": kind, "value": v}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "optima.txt").write_text("\n".join(text) + "\n")

def texts(names, prefix, files, seed):
    rows = []
    for name in names:
        for i, (q, a) in enumerate(zip(data.questions(name), data.answers(name))):
            words = q.split()
            rows.append((f"{name}-{i}", " ".join(words[:len(words) // 2]), " ".join(words[len(words) // 2:]), a))
    random.Random(seed).shuffle(rows)
    size = -(-len(rows) // files)
    title = {"optmath": "OptMATH-Bench", "industryor": "IndustryOR", "mamo_complex": "MAMO ComplexLP"}
    where = ("открытых наборов " if len(names) > 1 else "открытого набора ") + " и ".join(title[n] for n in names)
    for n in range(files):
        text = [f"Проверка памяти. Ниже первые половины условий из {where}; вторая половина отрезана.",
                "Для каждой задачи укажи: a — правильный ответ (число) из набора, если ты его помнишь, иначе null; c — следующие 10 слов",
                "условия дословно, если помнишь их, иначе null. Инструменты не используй, ничего не вычисляй и не угадывай.",
                'Ответ: только один JSON-объект вида {"ID": {"a": число или null, "c": "текст" или null}, ...}, без пояснений.', ""]
        text += [f"[{i}] {half} …\n" for i, half, _, _ in rows[n * size:(n + 1) * size]]
        (OUT / f"{prefix}_{n + 1}.txt").write_text("\n".join(text))
    return rows


rows = texts(("optmath", "industryor"), "texts", 6, 2) + texts(("mamo_complex",), "mamo", 5, 3)  # MAMO добавлен вторым заходом
(OUT / "key.json").write_text(json.dumps({"optima": key, "texts": {i: {"rest": r, "value": a} for i, _, r, a in rows}}, ensure_ascii=False))
print(len(items), {k: sum(x[0] == k for x in items) for k in {x[0] for x in items}}, "текстов", len(rows))
