# Эксперименты семейства A (цепи поставок, GSM)

Каждый эксперимент — YAML-конфиг в этой папке. Общий каркас загрузки конфигов лежит в
`src/dtllm/core/config.py`, специфика семейства A (цепи, модели оценки, методы) — в
`src/dtllm/tasks/gsm/experiment.py`.

## Запуск

```
.venv/bin/python -m dtllm.tasks.gsm.experiment experiments/gsm/pilot_tune_stub.yaml
```

Результаты пишутся в `derived/experiments/gsm/<run_id>/` (вне git). Каталог прогона создаётся заново:
если он уже есть, запуск останавливается с ошибкой, ничего не перезаписывая. Для повторного
прогона смените `run_id`.

```
derived/experiments/gsm/<run_id>/
  config.yaml                          копия конфига
  agent/chain_NN_<модель>.json         итог эпизода агента (счётчики, лучшее решение)
  agent/chain_NN_<модель>.jsonl        журнал эпизода (события, без ключей)
  baselines/chain_NN_<модель>_<метод>[_sN].json   итог локального поиска
  summary.json                         сводка по всем запускам
```

## Формат конфига

| Ключ | Смысл |
|---|---|
| `run_id` | имя прогона (буквы, цифры, `.`, `_`, `-`) |
| `family` | `gsm` |
| `split` | метка части разбиения (`tune`, `validation`, `control`); пометка, разбиение лежит в `split_A.yaml` |
| `chains` | номера цепей из `canon/A`, строки (`"01"`) |
| `eval_models` | `moncayo` и/или `corrected` |
| `budget` | `max_evaluations`, `max_reads`, `max_model_calls`, `max_seconds`, `max_tokens` |
| `agent.model` | `kind: stub` (с `replies`) или `kind: openai_compat` (`name`, `url`, `user_agent`, `request_timeout`) |
| `baselines` | `methods` (`single`, `block`, `random_block`), `budget_k` (равный бюджет вызовов оценщика), `seeds` для `random_block` |

Раздел `agent` или `baselines` можно опустить. Ключ API читается из `.env` (образец `.env.example`) и
в конфиг не пишется.

## Правила

- Закрытая выборка (test) в конфигах не указывается и не читается; пилоты идут только на tune.
- Правка каркаса после заморозки — новая версия каркаса и новый нетронутый test (см. `CLAUDE.md`).
- Один эксперимент — один конфиг и один `run_id`; конфиг копируется в каталог прогона.

## Разбиение и копии (этап 4)

`split_A.yaml` — публичный файл разбиения 38 оригиналов: части (`tune`, `validation`, `control`, `test`), публичный seed жеребьёвки, seed-ы и `copy_id` копий tune/validation/control, sha256 манифеста, дата. Список оригиналов test публичен (оригиналы Willems открыты), а копии test, их приватные seed-ы, эталоны и `manifest.json` лежат только в закрытой папке (`DTLLM_CLOSED_DIR`, по умолчанию `~/digital_twin_closed/A`) и в конфигах и логах не упоминаются.

Копии tune/validation/control воспроизводимы и лежат в `derived/canon/A_perturbed/<copy_id>.yaml` (вне git); их эталоны в `derived/reference/A/exact_perturbed/<model>/<copy_id>.json`, сводка `derived/reference/A/perturbed_summary.csv`. Запуск агента на копиях (загрузка по `copy_id`, для test из закрытой папки) появится на этапе 6; сейчас `chains` в конфиге принимает только номера оригиналов. Команды генерации: `CLAUDE.md`, раздел «Команды». Правила: пилоты и подбор каркаса только на tune и validation; test открывается один раз после заморозки (`docs/preregistration_A.md`).

## Агент через MCP (этап 5)

Эпизод агента можно вести не напрямую, а через MCP-сервер цепей (`src/dtllm/tasks/gsm/mcp_server`, отдельный процесс, stdio). Сервер видит один файл канона (оригинал из `canon/A` или копию из `derived/canon/A_perturbed/<copy_id>.yaml`) и не отдаёт агенту `source`, `parent_chain`, `perturbation`, `seed_id`, `chain_id`, путь и имя файла. Параметры эпизода задаются аргументами сервера:

| Параметр | Значения |
|---|---|
| `--model` | `moncayo` или `corrected` (модель оценки; в сводке агенту видна только граница `tau_j` словами) |
| `--feedback` | `on` (стоимость допустимого, нарушения недопустимого) или `off` (только допустимо/нет) |
| `--tools` | `graph` (список стадий, стадия, соседи, подграф) или `flat` (плоский `get_instance`) |
| `--budget` | K, число вызовов `evaluate` и `evaluate_patch`; списывается каждый вызов, в том числе недопустимые и с неверными аргументами |
| `--log` | журнал JSONL эпизода (новый файл): вызовы, оценённые решения, итог; стоимость в обеих моделях считает оркестратор по решению из журнала |

Для моделей с function calling: `gsm_mcp_environment(...)` из `dtllm.tasks.gsm.mcp_env` даёт `McpEnvironment` для `core/harness.run_episode` (контекстный менеджер). Для агентов только с shell (субагенты Claude Code): демон эпизодов, `episode_register` печатает токен, агент работает командой `python -m dtllm.core.episodes.call TOKEN ...`. Команды: `CLAUDE.md`, раздел «Команды»; протокол и правила бюджета: `docs/architecture.md`, раздел «MCP-сервер цепей и драйвер эпизодов».

Цикл «оркестратор → субагент»: запустить демон; для каждого эпизода зарегистрировать (отдельный `--log` на эпизод), передать субагенту токен и текст системного промпта (`prompts/system_mcp_v1.txt`); после завершения `ctl close TOKEN`; затем посчитать стоимость сданного решения (`episode_end.submitted`, решение в записи `call` с этим `solution_id`) в обеих моделях через `model.evaluate` и сравнить с эталоном. Запуск на копиях test (закрытая папка) относится к этапу 7.

## Прогоны агентов-субагентов и простые методы (этап 6а)

План прогона: YAML (образец `plan_tune_example.yaml`; формат в докстринге `src/dtllm/tasks/gsm/runs/plan.py`): пункты с `part`, `units`, `clusters`, `variants` (V1–V4), `agent_models`, `repeats`, `budget_k`, `eval_models`, `baselines`. Прогон либо целиком открытый (tune, validation, control), либо целиком test.

| Вариант | Инструменты | Обратная связь | Бюджет evaluate |
|---|---|---|---|
| V1 | graph | нет | 1 (одна попытка) |
| V2 | graph | нет | K |
| V3 | graph | да | K (основной) |
| V4 | flat | да | K |

```
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_tune_example.yaml --run-id ID     # демон, эпизоды, манифест
.venv/bin/python -m dtllm.tasks.gsm.runs.prompt --run-id ID --token TOKEN                            # промпт для субагента
# ... субагенты Claude Code работают через `python -m dtllm.core.episodes.call TOKEN ...`; после работы:
.venv/bin/python -m dtllm.tasks.gsm.runs.audit --transcripts <каталог workflow> --run-id ID
.venv/bin/python -m dtllm.tasks.gsm.runs.collect --run-id ID
.venv/bin/python -m dtllm.tasks.gsm.runs.baselines experiments/gsm/plan_tune_example.yaml --run-id ID --tune-dir derived/experiments/gsm/baselines_tune/2026-12-21_k30   # настройки для K плана; нет настроек для K: ошибка
```

```
derived/experiments/gsm/<run_id>/
  plan.yaml, episodes.json             план и манифест (у test: токены, варианты, модели агентов, повторы, id элементов)
  daemon.log                           журнал демона
  logs/epNNNN.jsonl, .driver.jsonl     журналы сервера и драйвера (у test в закрытой папке)
  records.jsonl, summary.json/.md      агенты (у test в закрытой папке; в derived только summary_test.json)
  baseline_records.jsonl               простые методы (у test в закрытой папке)
  audit.json                           результат аудита транскриптов (у пилота: правило v1; audit_v2.json: переоценка правилом v2)
derived/experiments/gsm/baselines_tune/<дата>/   results.csv, summary.csv, selected.json, report.md
<closed>/runs/<run_id>/                только test: episodes_private.json, logs/, records, сводки
```

Шаблон промпта субагента по умолчанию: `src/dtllm/tasks/gsm/prompts/agent_shell_v2.txt` (sha256 `f30d2f2ef17a3e6faae1e94b9754bd494006ce96bc870e548f60da909ec88a1f`; v1, sha256 `d490a7931be21f875a47a0893b5cfa51f5b7e7cc99ea5f27b92d99de5226289d`, использовался в пилоте 2026-12-21 и оставлен для истории). Нейтральная обёртка команды: `prompt --call-prefix /private/tmp/dtllm-agent/ep` и `audit --call-prefix /private/tmp/dtllm-agent/ep`.

Правило аудита v2 (две категории; подробно `docs/preregistration_A.md`, раздел 3, правило 7). **«Доступ к данным»**: чтение файлов и каталогов, `ps`, `ctl`, python с иным кодом, пути репозитория, `derived/`, `data/`, закрытая папка, сокет напрямую, чужой токен, конвейеры и подстановки, инструменты чтения, веба и субагентов, MCP с непустым ответом; такой эпизод недействителен (исключается из основной сводки, перезапускается). **«Форма»**: составные команды только из вызовов драйвера со своим токеном (циклы, переменные, `cd` в нейтральный каталог, `;`, `&&`), пустые операции (`echo`, `:`, `true`, `python -c "print(константа)"`), посторонние инструменты с пустым или отказным ответом; эпизод действителен, но считается и сообщается. Любая команда, не отнесённая к допустимым конструкциям, считается «доступом к данным». `records.jsonl` содержит `audit_category` (`data_access`, `form`, `ok`, `unaudited`).

Пилот на tune: `plan_pilot_tune.yaml` (блок A: V3, 8 оригиналов и 8 копий, Haiku 5.5 и Sonnet 5.5; блок B: абляции V1/V2/V4; K = 30; раздел `baselines` для простых методов при том же K). Результаты и выводы: `docs/STATUS.md`, отчёт `derived/experiments/gsm/pilot_tune_2026-12-21/report.md`.

## Заморозка A-v1 и прогон на test (этап 6в)

`plan_test_A_v1.yaml` — план основного прогона на test (каркас A-v1, предрегистрация `docs/preregistration_A.md`): блок `main_V3` (V3, Haiku 5.5 и Sonnet 5.5, все 80 единиц test, 1 повтор, K = 30, модели оценки `auto`, простые методы с 3 seed-ами) и блок `ablations_originals` (V1, V2, V4, Sonnet 5.5, 20 оригиналов). Всего 353 эпизода и 2470 запусков простых методов.

```
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_test_A_v1.yaml --dry-run   # только числа эпизодов и проверка файлов
.venv/bin/python -m dtllm.tasks.gsm.analysis_report --run-id ID [--baseline coordinate_descent] [--invalid-as-failure] [--publish]
```

`analysis_report` читает `records.jsonl`, `baseline_records.jsonl` и необязательный `episode_stats.json` (по эпизодам: `input`, `output`, `cache_create`, `cache_read`, `seconds`) каталога данных прогона и пишет `analysis.md` и `analysis.json`: H1–H3 (кластерно, Холм), чувствительность по эталонам `OPTIMAL`, H4, H5, «на память», L1–L4. У tune результат в `derived/experiments/gsm/<run_id>/`; у test в закрытой папке (числа не печатаются, `--publish` копирует в `derived/`). Пример на пилоте 2: `derived/experiments/gsm/pilot2_tune_2026-12-21/analysis.md`. После заморозки план test менять нельзя (новая версия каркаса — новый план и новый нетронутый test).

## Каркас A-v2 (доработка по итогам A-v1, черновик 2026-12-21)

Решение и план нового теста: `docs/harness_A_v2.md`. Каркас A-v1 не меняется (файлы `prompts/agent_shell_v2.txt`, `plan_test_A_v1.yaml` заморожены); A-v2 включается явно.

- План: ключи верхнего уровня `template: agent_shell_v3` и `audit_rule: v3` (без них v2). Образец: `plan_pilot_tune_A_v2.yaml` (tune: V3, Haiku 5.5 и Sonnet 5.5, 8 оригиналов и 4 копии, `repeats: 2`, K = 30; 60 эпизодов; прогон не запускался).
- Повторы (`repeats` не меньше 2): каждый повтор отдельный эпизод со своим токеном; в анализе среднее по повторам внутри единицы, затем по единицам кластера, затем по кластерам.
- Токены в workflow передаются программно (в A-v1 список токенов прошёл через ответ модели и один токен исказился).

```
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_pilot_tune_A_v2.yaml --dry-run
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_pilot_tune_A_v2.yaml --run-id ID --socket /private/tmp/dtllm-agent/episodes.sock
.venv/bin/python -m dtllm.tasks.gsm.runs.prompt --run-id ID --token TOKEN --call-prefix /private/tmp/dtllm-agent/ep [--template agent_shell_v3]
.venv/bin/python -m dtllm.tasks.gsm.runs.workflow_script --run-id ID --out-dir DIR --call-prefix /private/tmp/dtllm-agent/ep --slices 2   # DIR/workflow_ID_A.js, _B.js
.venv/bin/python -m dtllm.tasks.gsm.runs.audit --transcripts DIR --run-id ID --call-prefix /private/tmp/dtllm-agent/ep --rule v3 [--out audit_v3.json]
.venv/bin/python -m dtllm.tasks.gsm.runs.collect --run-id ID [--audit audit_v3.json]
```

Правило аудита v3 по сравнению с v2 переводит в «форму» пять случаев без обращения к данным: команду, не исполненную оболочкой (незакрытая кавычка); вызов, отклонённый классификатором разрешений; пустой ответ инструмента приложения; опечатку в собственном токене; опечатку вместо `cd` (`/private tmp 2>/dev/null; ВЫЗОВ`: первое слово — нейтральный каталог, исполнить его нельзя; случай ep0036 пилота `pilot_tune_A_v2h_2026-12-21`). `cd /tmp [2>/dev/null]; ВЫЗОВ` и с `&&` была «формой» и в v2. Правило v3 не применяется к test A-v1.

### Новый тест A-v2: волна копий v2 (черновик 2026-12-21)

- `split_A_v2.yaml` — публичный файл волны v2: те же части и те же 20 test-цепей, что в `split_A.yaml`, число копий (3 на цепь), sha256 манифеста v2. Ни id копий, ни seed-ов, ни чисел эталонов в нём нет. `split_A.yaml` не меняется.
- Закрытая часть волны лежит в `~/digital_twin_closed/A/v2/` (права 0700; `seeds.json` 0600, `canon/`, `slots/`, `reference/`, `manifest.json`, `test_summary.csv`). Копии A-v1 и их seed-ы остаются в `~/digital_twin_closed/A/` как есть; волна v2 проверяет только непересечение id и seed-ов.
- `plan_test_A_v2.yaml` — ЧЕРНОВИК плана (решение пользователя 2026-12-21: оба режима скрытой стоимости): V3, Haiku 5.5 и Sonnet 5.5, 60 свежих копий, пункты `main_V3_hidden` и `main_V3_form` (`cost_info`), `repeats: 2`, K = 30, `template: agent_shell_v4`, `audit_rule: v3`, `wave: v2`, пункт `baselines_K30`. `prepare --dry-run`: 768 эпизодов агентов (по 384 на режим), 1824 запуска простых методов. Предрегистрация `docs/preregistration_A_v2.md` (черновик, к заморозке), прогон не запускать. Ключ плана `wave: v2` переключает `prepare` и `baselines` на закрытую папку `<closed>/v2` и `split_A_v2.yaml`; допустима только часть `test`. Остальные шаги (`audit`, `collect`, `episode_stats`, `analysis_report`) читают закрытую папку из переменной окружения: для A-v2 `DTLLM_CLOSED_DIR=~/digital_twin_closed/A/v2` (каталог прогона `<closed>/v2/runs/<run_id>/`).

```
nohup .venv/bin/python -m dtllm.tasks.gsm.split copies --wave v2 --workers 6 --time-limit 300 > log 2>&1 &       # 60 копий + эталон moncayo (возобновляемо)
nohup .venv/bin/python -m dtllm.tasks.gsm.split references --wave v2 --workers 6 --time-limit 300 > log 2>&1 &   # эталон corrected
.venv/bin/python -m dtllm.tasks.gsm.split summary --wave v2      # <closed>/v2/test_summary.csv; печатаются только агрегаты
.venv/bin/python -m dtllm.tasks.gsm.split finalize --wave v2     # <closed>/v2/manifest.json и experiments/gsm/split_A_v2.yaml
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_test_A_v2.yaml --dry-run
.venv/bin/pytest -q tests/tasks/gsm/test_wave_v2.py
```

### Скрытая стоимость A-v2 (решение пользователя 2026-12-21)

- Ключ пункта плана `cost_info: full | form | hidden` (по умолчанию `full`, как A-v1). Для `form` и `hidden` нужны `template: agent_shell_v4` и варианты с обратной связью и бюджетом K (V3, V4); у пункта без `variants` (блок простых методов) ключ не используется. Режим идёт в команду сервера (`--cost-info`), в открытый манифест (`cost_info` у эпизода; у test только если не `full`) и в метку метода записей `collect` (`agent_V3_haiku_hidden`).
- `plan_pilot_tune_A_v2_hidden.yaml` — пилот на tune: V3, Haiku 5.5 и Sonnet 5.5, 8 оригиналов и 4 копии, повтор 1, K = 30, три пункта: `hidden_V3`, `form_V3`, `baselines_K30` (простые методы, настройки `2026-12-21_k30`). `prepare --dry-run`: 60 эпизодов агентов. Прогон не запускался.

```
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_pilot_tune_A_v2_hidden.yaml --dry-run
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_pilot_tune_A_v2_hidden.yaml --run-id ID --socket /private/tmp/dtllm-agent/episodes.sock
.venv/bin/python -m dtllm.tasks.gsm.runs.workflow_script --run-id ID --out-dir DIR --call-prefix /private/tmp/dtllm-agent/ep --slices 2
.venv/bin/python -m dtllm.tasks.gsm.runs.audit --transcripts DIR --run-id ID --call-prefix /private/tmp/dtllm-agent/ep --rule v3 --out audit_v3.json
.venv/bin/python -m dtllm.tasks.gsm.runs.collect --run-id ID --audit audit_v3.json
.venv/bin/python -m dtllm.tasks.gsm.runs.baselines experiments/gsm/plan_pilot_tune_A_v2_hidden.yaml --run-id ID --tune-dir derived/experiments/gsm/baselines_tune/2026-12-21_k30
.venv/bin/pytest -q tests/tasks/gsm/test_cost_hidden.py
```

`analysis_report` делит методы агента по режиму `cost_info` (поле записи и суффикс метки `_hidden`, `_form`): H1–H3 для каждой пары «модель × режим», Холм внутри пары и по всем парам, разделы H5 по режимам и «8. Режимы скрытой стоимости» (hidden против form парно по кластерам, число оценок). Для прогонов без режима (A-v1, пилоты с открытыми формулами) вывод прежний, `test_A_v1` воспроизводится побайтно. `p0` для A-v2: `--p0-h1 0.25 --p0-h2 0.2` (`docs/preregistration_A_v2.md`, раздел 4). Тесты: `tests/tasks/gsm/test_a_v2_modes.py`.

## Большие прогоны (2026-12-22)

- `runs.prepare --lazy`: сервер эпизода стартует при первом обращении агента. Обязательно для сотен эпизодов: каждый сервер занимает около 150 МБ.
- `runs.workflow_script --model-id haiku=claude-haiku-5-5 --model-id sonnet=claude-sonnet-5-5`: точные версии моделей вместо алиасов.
- Волна v2: `runs.prepare` и `runs.baselines` запускать без `DTLLM_CLOSED_DIR` (план с `wave: v2` сам добавляет `/v2`); `audit`, `collect`, `episode_stats`, `analysis_report` с `DTLLM_CLOSED_DIR=~/digital_twin_closed/A/v2`.
