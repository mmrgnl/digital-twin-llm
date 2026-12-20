# Архитектура кода (семейство A, проект MCP-агента)

Статус: рабочая спецификация, 2026-12-20. Общая для всех этапов `docs/plan_mcp_agent.md`. Код пишется по ней; если реализация вынуждает отступить, отступление записывается сюда.

## Окружение

- Python 3.12 в `.venv` (создаётся `uv venv --python /usr/local/bin/python3.12 .venv`). Зависимости в `pyproject.toml`, lock-файл `uv.lock`. Запуск: `.venv/bin/python`, тесты `.venv/bin/pytest`.
- Пакет `dtllm` в `src/dtllm/`, тесты в `tests/`, схемы в `schemas/`, канон в `canon/A/`.
- Производные данные (эталоны, журналы, прогоны) — в `derived/` (вне git). Закрытая часть (манифест test, приватные seed-ы, эталоны закрытых копий) — **вне репозитория**, в `~/digital_twin_closed/A/`. Код читает её путь из переменной окружения `DTLLM_CLOSED_DIR`; агенту и MCP-серверу этот путь не передаётся.
- Исходные данные `data/` только читать.
- Фактические версии (снимок 2026-12-20, `uv.lock`): Python 3.12.0, highspy 1.16.1, mcp 2.4.0, ortools 9.15.6755, xlrd 2.0.2, pandas 3.1.2, numpy 2.5.5, scipy 1.18.1, networkx 3.7, pyyaml 6.0.5, jsonschema 4.26.0, anthropic 2.23.0, openai 3.74.1, pytest 9.2.0.

## Модули

| Модуль | Назначение |
|---|---|
| `dtllm.paths` | Пути к данным, канону, `derived/`, закрытой папке |
| `dtllm.canon.convert` | `.xls` Willems → `canon/A/chain_NN.yaml` (+ хэш источника) |
| `dtllm.canon.load` | Загрузка и проверка канона по `schemas/canon_chain.schema.json` |
| `dtllm.model.derived` | Производные величины в двух режимах агрегации |
| `dtllm.model.evaluate` | Оценщик: стоимость, допустимость, нарушения |
| `dtllm.reference.moncayo` | Парсер логов Gurobi всех групп прогонов → снимки решений |
| `dtllm.exact.milp` | Точный солвер (HiGHS) в двух моделях |
| `dtllm.perturb` | Возмущённые копии с seed-ами |
| `dtllm.split` | Разбиение, манифест с хэшами |
| `dtllm.mcp_server` | MCP-сервер (`mcp` v2, `MCPServer`, stdio) |
| `dtllm.agent` | Цикл агента, провайдеры LLM, драйвер для внешнего агента |
| `dtllm.baselines` | Простые методы без LLM |

## Канон цепи (`canon/A/chain_NN.yaml`)

```yaml
chain_id: "07"
source: {file: "MSOM-06-038-R2 Data Set in Excel.xls", sha256: "...", sheets: ["07_SD", "07_LL"]}
flags: {relDepth_order_artifact: false, mixed_service_levels: false}
stages:            # в порядке строк листа NN_SD (порядок важен для режима moncayo)
  - {id: "Manuf_0001", stage_time: 10.0, stage_cost: 1.5, avg_demand: 0.0, std_dev_demand: 0.0,
     service_level: 0.0, max_service_time: 0.0, rel_depth: 2, stage_time_std: null}
arcs:              # в порядке строк листа NN_LL
  - {source: "Part_0001", target: "Manuf_0001"}
```

Пропуски в листах заменяются нулём, как в `main.py` (`fillna(0)`); правило записано в схеме.

## Модель (строго по `main.py`, файл в `data/.../main.py`)

Производные (`dtllm.model.derived`, аргумент `aggregation`):
- старт: `cum_cost_j = stage_cost_j`, `cum_std_j = std_dev_demand_j`;
- `cum_std`: каждой стадии `a` прибавить к каждому предшественнику `p`: `cum_std_p = sqrt(cum_std_p² + cum_std_a²)` (по каждой дуге, с кратностью путей);
- `cum_cost`: каждой стадии `a` прибавить к каждому преемнику `s`: `cum_cost_s += cum_cost_a`;
- порядок обхода: `aggregation="moncayo"` — устойчивая сортировка стадий по `rel_depth` (по возрастанию для `cum_std`, по убыванию для `cum_cost`; при равенстве — порядок строк листа), ровно как `main.py`; `aggregation="topological"` — обратный топологический порядок для `cum_std`, топологический для `cum_cost`;
- `max_time_j = T_j + max(max_time предшественников)`, у источников `T_j`;
- `z = norm.ppf(max service_level по стадиям без преемников)`;
- `coef_j = 0.2 · z · cum_cost_j · cum_std_j`.

Решение: целые `S_j` для всех стадий, целые `SI_j` для стадий с предшественниками (у источников `SI = 0`). `τ_j = SI_j + T_j − S_j`.

Ограничения (оба режима): `0 ≤ S_j ≤ floor(max_time_j)`; `0 ≤ SI_j ≤ floor(max_time_j − T_j)`; `τ_j ≥ 0`; `S_i ≤ SI_j` на каждой дуге `(i, j)`; `S_j ≤ max_service_time_j` у стадий без преемников. Режим `model="moncayo"` добавляет скрытую границу `τ_j ≤ max_time_j − T_j` у стадий с предшественниками (`main.py`, строки 278 и 284). Допуск сравнения 1e-9.

Стоимость: `Σ_j coef_j · sqrt(τ_j)`.

Две модели:
- `model="moncayo"`: скрытая граница + `aggregation="moncayo"` (H1);
- `model="corrected"`: без скрытой границы + `aggregation="topological"` (H2).

Нарушение возвращается как `{"constraint": "<тип>", "stage": "<id>" | "arc": ["<i>", "<j>"], "amount": <число>}`; типы: `integrality`, `bounds_S`, `bounds_SI`, `tau_nonneg`, `arc`, `service_time`, `hidden_bound`, `missing_stage`, `unknown_stage`.

## Эталоны (`derived/reference/A/`)

- `moncayo/<group>/chain_NN.json`: группа (`1min`, `4min`, `10min`, `35min`), S и SI (округлённые до целых), стоимость из лога, граница, зазор, статус, версия Gurobi, точные стоимости в обеих моделях, допустимость в обеих моделях.
- `exact/<model>/chain_NN.json`: статус (`OPTIMAL`/`TIME_LIMIT`), стоимость, граница, зазор, S, SI, время, версия HiGHS, лимит времени, дата.

## Правила для всех этапов

- Документы и комментарии по-русски, идентификаторы по-английски.
- Каждый модуль покрыт тестами в `tests/`; `pytest` проходит целиком перед завершением этапа.
- Реальные команды запуска дописываются в раздел «Команды» `CLAUDE.md`.
- После этапа — запись в `docs/STATUS.md`.
- Ни один модуль, доступный агенту (MCP-сервер, драйвер), не читает `DTLLM_CLOSED_DIR` и `derived/reference/`.

## Фактические отличия от спецификации (этап 1, 2026-12-20)

- Добавлена зависимость `openpyxl` (чтение `Graphs/instance_description.xlsx`), `pyproject.toml` и `uv.lock` обновлены.
- Лист `NN_SD` содержит столбцы: `Stage Name, stageCost, relDepth, stageClassification, avgDemand, stdDevDemand, maxServiceTime, serviceLevel, stageTime, stdDev stageTime, stageTime_k, stageTime_%_k (k=1..6), xPosition, yPosition`. В канон попадают поля спецификации; `stage_time_std` = столбец `stdDev stageTime` (пропуск = null, а не 0: у стадий с детерминированным временем разброса нет). Не сохраняются: `stageClassification`, дискретное распределение времени `stageTime_k` и `stageTime_%_k`, `xPosition`, `yPosition`. Классификацию восстанавливает префикс имени стадии.
- Формат YAML: стадии и дуги — строки во flow-стиле, `source` — одна строка с `sheets`; запись собственным детерминированным писателем (`dtllm.canon.convert.dump_chain`), числа через `repr(float)`.
- `Derived` дополнительно содержит `sinks` (стадии с предшественниками и без преемников, как `stage_no_successor` в `main.py`); `z` берётся по ним. Порядок топологического обхода: алгоритм Кана, среди готовых стадий первая по строкам листа.
- `main.py` берёт стадии по номеру строки для первых `G.number_of_nodes()` строк; в данных все стадии имеют дуги, поэтому расхождения нет (проверено тестом на всех 38 цепях).
- Загрузчик дополнительно проверяет: нет петель, флаги в каноне совпадают с пересчитанными из данных.

## Фактические отличия от спецификации (этап 2, 2026-12-20)

- Файл `hint_start_<G>min/sol_gurobi/gurobi_instance_NN.csv` на деле полный лог Gurobi 9.5.1 (во всех 190 файлах; mac64 rosetta2) плюс таблица решения. Структура: строка `Best objective X, best bound Y, gap Z%`; статус по тексту (`Optimal solution found` → `OPTIMAL`, `Solve interrupted` → `INTERRUPTED`: остановка колбэком по таймеру, неулучшение 10 мин в `main.py`); `Time to run:, <сек> ,seconds`; `The value of the objective using Gurobi is, <стоимость>` (округлена до сотых); затем строки `стадия , SI , T , S`. Предупреждения `max constraint violation ... Piecewise linearization` в 169 файлах: источник занижения лога относительно точной формулы.
- Группы `1min`, `4min`, `10min`, `35min` присутствуют для всех 38 цепей (152 файла); отсутствующих нет. Папка `sol_gurobi/` верхнего уровня побайтно совпадает с `hint_start_10min/sol_gurobi/`.
- Снимок `moncayo/<group>/chain_NN.json` содержит: `chain_id, group, source_file, gurobi_version, status, log_cost, best_bound, gap_pct, runtime_s, max_round_dev, stage_time_mismatch, S, SI, exact.{moncayo,corrected}.{cost, feasible, violations}`. Статусы: `OPTIMAL`, `INTERRUPTED` (а не `TIME_LIMIT`, как предполагалось).
- Нарушения `missing_stage`, `integrality` содержат дополнительное поле `var` (`S` или `SI`). `evaluate` возвращает также `tau` и `model`; принимает необязательный `derived`, чтобы не пересчитывать производные в цикле.
- `SI` источника отсутствует или равен 0; ненулевой `SI` источника даёт `bounds_SI` (верхняя граница `floor(max_time - T) = 0`).
- Нецелые значения не округляются; недопустимое решение получает стоимость, если заданы все `S`, нужные `SI` и `tau >= -1e-9`.
- Относительная разница в калибровке: `(точная_moncayo - лог) / лог`.

## Фактические отличия от спецификации (этап 3, 2026-12-20)

- Точный MILP `dtllm.exact.milp.solve(chain, model, time_limit, mip_rel_gap=1e-9, warm_start=None, max_vars=3_000_000)`: HiGHS 1.16.1 через `highspy` (один поток на задачу, `mip_feasibility_tolerance=1e-9`, `mip_abs_gap=1e-9`). Формулировка точная, без кусочно-линейного приближения: переменные `S_j`, `SI_j` (только у стадий с предшественниками) целые; one-hot бинарные `y[j,k]` по значениям `tau = T_j + k`, `k` целое, `tau >= 0`; стоимость `coef_j * sqrt(tau) * y`; связь `SI_j + T_j - S_j = sum tau*y`; дуги `S_i <= SI_j`; `S_j <= max_service_time_j` у стадий без преемников. Верхняя граница `tau`: у источников `T`, у остальных `max_time - T` (moncayo) или `max_time` (corrected). `coef` и `max_time` берутся из `compute_derived` с агрегацией модели.
- Модели различаются не только скрытой границей, но и коэффициентами (агрегация `moncayo` против `topological`). Поэтому стоимости двух моделей на цепях 19, 23, 24 и, возможно, других несравнимы напрямую, а «corrected <= moncayo по стоимости» выполняется не всегда (например, цепь 32: 307968 против 288120, обе модели не закрыты за лимит).
- Проверка: каждое найденное решение (включая лучшее при `TIME_LIMIT`) проходит `evaluate` в той же модели; `feasible=False` или расхождение стоимости более `1e-6` относительной вызывает `ExactError`. В результате `cost` это стоимость оценщика.
- Результат `ExactResult`: `status` (`OPTIMAL`, `TIME_LIMIT`, `INFEASIBLE`, `NOT_ATTEMPTED`), `cost`, `best_bound`, `gap = (cost - bound)/cost`, `S`, `SI`, `runtime`, `n_vars`, `highs_version`, `reason`, `warm_start_used`. `NOT_ATTEMPTED` возвращается без построения модели, если число переменных больше порога (в прогоне ни разу не сработало: максимум около 134 тыс. переменных).
- Warm start: решение Moncayo 35min (`setSolution`), включено по умолчанию в CLI (`--no-warm-start` отключает), на корректность не влияет (тест). Файл эталона содержит `warm_start_used`.
- CLI `dtllm.exact.run` пишет `derived/reference/A/exact/<model>/chain_NN.json` (поля `ExactResult` плюс `chain_id`, `n_stages`, `time_limit`, `snapshot_date`, `solver`). `dtllm.exact.summary` пишет `derived/reference/A/exact_summary.csv`. Признак «доказанно оптимально по H1» это `status_moncayo == OPTIMAL` и `|rel_gap_moncayo| <= 1e-6`; тривиальность это `OPTIMAL` и стоимость `S=SI=0` совпадает с оптимумом (допуск 1e-9).
- Лимиты в снимке: 600 с на задачу для всех цепей; цепи 16 и 19 в модели moncayo пересчитаны с лимитом 1500 с (при 600 с были `TIME_LIMIT`, на 1500 с `OPTIMAL`). Время решения зависит от машины (8 ядер, 4 задачи параллельно).
