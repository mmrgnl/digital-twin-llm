# CLAUDE.md

Рабочие инструкции для Claude Code в этом репозитории. Описание проекта: `README.md`. Что сделано и что дальше: `docs/STATUS.md`.

## Суть проекта (в двух строках)

Исследование: цифровой двойник предприятия в графе + LLM-агент-оптимизатор. Проверяем, находит ли настроенный и замороженный «каркас» агента (harness) на закрытых примерах те же решения, что эксперты или точные солверы. Стенд собираем на трёх семействах задач с известным оптимумом: **A** Willems-38 + Moncayo-Martínez, **B** SALBP, **C** IHTC-2024 (малые экземпляры).

## Язык и стиль

- Документы, комментарии, коммиты, ответы в чате: по-русски. Идентификаторы в коде, имена полей схем и файлов: по-английски.
- Термины из отчёта не переименовывать: каркас (harness), эталон, BKS, L1–L4 (эффект, рычаги, ограничения, стоимость), закрытая выборка (held-out), tune/validation/test.
- Отчёты, сводки и инструкции: только локальные файлы в репозитории и текст в чате. Artifacts и Claude Docs не создавать и не предлагать (правило пользователя).

## Структура репозитория

```
README.md                          описание проекта
CLAUDE.md                          этот файл
docs/STATUS.md                     сделано / в работе / план (обновлять при каждом заметном шаге)
Цифровой_двойник_исследование.pdf  исходный исследовательский отчёт, части A–E (20 стр.)
optimal_reference_sets.md          РЕШЕНИЕ от 04.11.2026: семейства A, B, C; протокол для A; чек-лист
три_семейства_план.md              план по трём семействам: развилки, разбиение, риски
data/README.md                     описание скачанных данных, источники, MD5
data/A_willems38_moncayo/          семейство A (Zenodo 8209331)
data/B_salbp/                      семейство B (Scholl 1993, Otto 2013, Zenodo 19738379)
data/C_ihtc2024/                   семейство C (ihtc2024.github.io)
```

Код класть в `src/`, тесты в `tests/` (зеркалят структуру `src/`), схемы в `schemas/`, YAML-каноны в `canon/`, эксперименты (конфиги и README) в `experiments/<семейство>/`. Один пакет `dtllm`:

```
src/dtllm/
  core/                общее для всех цифровых двойников, без предметных терминов
    budget.py          Budget, Counters
    environment.py     протокол среды задачи (brief, tool_specs, call, best), ToolSpec, ToolError
    harness.py         цикл агента (промпт, ответ модели, инструмент, бюджет, телеметрия)
    llm/               base.py (AgentModel, ScriptedStub), openai_compat.py (urllib, повторы, .env)
    telemetry.py       журнал JSONL без ключей
    config.py          загрузка YAML-конфигов экспериментов, каталог прогона
    paths.py           REPO_ROOT, DERIVED_DIR, closed_dir()
  tasks/gsm/           семейство A (цепи поставок): всё про конкретный двойник
    canon/ model/ reference/ exact/   канон, оценщик, эталоны Moncayo, точный MILP
    environment.py     среда GSM (модель оценки moncayo | corrected), prompts/system_v1.txt
    baselines.py       общий старт и три локальных поиска (single, block, random_block)
    agent_cli.py       эпизод агента на цепи; experiment.py запуск эксперимента по конфигу
    paths.py           пути данных A; mcp_server/ заглушка этапа 5
    perturb/           возмущённые копии (независимо по стадиям, сырые параметры) и фильтр копий
    split/             разбиение 38 цепей, копии, эталоны копий, манифест; analysis.py подсчёт H1–H3
```

`dtllm.core` не импортирует `dtllm.tasks` и не содержит слов stage/SI/chain/Willems/Moncayo (проверяет `tests/core/test_isolation.py`). Новое семейство (`salbp`, `ihtc`) добавляется как `tasks/<семейство>/` с той же раскладкой. Секреты — только в `.env` (вне Git, шаблон `.env.example`); в промптах, логах и телеметрии ключей быть не должно. Закрытые эталоны и манифест разбиений держать вне этого репозитория или в отдельной закрытой папке (см. ниже).

## Принятые решения (не пересматривать без нового решения пользователя)

1. Семейства: A (основное), B (второе), C (третье, закрытое целиком). Порядок работ: A → B → C. Источник: `optimal_reference_sets.md`.
2. Симулятор не обязателен. В фазе 1 «симулятор» = аналитический вычислитель стоимости (A), проверка допустимости (B), официальный валидатор `IHTP_Validator.cc` (C). DES и стохастика (SimPy) только в фазе 2.
3. Архитектура данных «канон + проекции»: YAML/JSON под git, проверка по JSON Schema; из него детерминированно строятся property graph (Neo4j, Apache AGE), RDF, реляционная схема, плоский JSON. Эксперименты: PostgreSQL + Parquet. Источник истины — канон.
4. Метрики: L1 эффект (разрыв до эталона), L2 рычаги, L3 ограничения, L4 стоимость поиска. Для B и C L2 (Жаккар по назначениям) не применять: оптимумов много, брать структурные метрики.
5. Эталон хранить как решение (значения рычагов), со снимком на дату, версией солвера и статусом (`OPTIMAL` или зазор), а не только как число.

## Жёсткие правила работы

- **Закрытая выборка неприкосновенна.** Не смотреть на результаты на test и не «подправлять» каркас по ним. Любая правка после заморозки — новая версия каркаса и новый нетронутый тест.
- **Манифест разбиений с хэшами** фиксируется до первого прогона агента на закрытой выборке. Оригинал и все его возмущённые копии лежат в одной части разбиения.
- **В промптах каркаса нельзя** упоминать конкретные экземпляры, числа и имена из настроечных кейсов. Длину промпта ограничивать.
- **Песочница агента:** симулятор/оценщик только для чтения, белый список рычагов, скрытые seed-ы и финальная оценка, эталоны физически недоступны.
- **Метки достоверности в документах:** `[П]` проверено по первоисточнику, `[В]` из вторичных описаний. Не повышать `[В]` до `[П]` без реальной проверки. Неподтверждённое помечать явно, не выдумывать цифры и лицензии.
- **Лицензии:** перед публикацией любых данных проверить лицензию. Известно: Zenodo 8209331 `other-open`; Zenodo 19738379 CC BY 4.0; лицензия IHTC и Willems-38 не найдена.
- **Эталоны подвижны** (BKS меняются): всегда указывать дату снимка и источник.
- **Утечка:** классические экземпляры (особенно SALBP, Willems-2008) модель могла видеть. Использовать возмущённые копии (приватные seed-ы), свежие экземпляры из генераторов, проверку «на память».

## Данные

- `data/` весит около 3,5 ГБ (основная часть — `B_salbp/zenodo_19738379/ML_datasets`, 3,4 ГБ) и **не коммитится** (см. `.gitignore`). В git лежит только `data/README.md`. Восстановление данных: источники и MD5 в `data/README.md`.
- Не удалять и не перезаписывать исходные файлы в `data/`. Производные данные писать в отдельные каталоги (например, `derived/`), тоже вне git, если большие.
- Большие файлы (zip, csv/parquet из Zenodo) не читать целиком в контекст: смотреть `head`, `wc`, схему.

## Команды

Проверено на этапе 0 (2026-12-20):

```
uv venv --python /usr/local/bin/python3.12 .venv   # создать окружение
uv sync                                            # поставить зависимости по uv.lock (пакет dtllm editable)
.venv/bin/python --version                         # 3.12.x
.venv/bin/pytest -q                                # все тесты
.venv/bin/pytest -q tests/tasks/gsm/test_env.py              # проверка окружения
```

Канон семейства A (этап 1, 2026-12-20):

```
.venv/bin/python -m dtllm.tasks.gsm.canon.convert                    # все 38 цепей -> canon/A/chain_NN.yaml (детерминированно)
.venv/bin/python -m dtllm.tasks.gsm.canon.convert --chains 01 19 38  # выбранные цепи (--out DIR: другой каталог)
.venv/bin/pytest -q tests/tasks/gsm/test_canon.py tests/tasks/gsm/test_derived.py
```

Оценщик и калибровка (этап 2, 2026-12-20):

```
.venv/bin/python -m dtllm.tasks.gsm.reference.moncayo     # derived/reference/A/moncayo/<группа>/chain_NN.json (152 снимка)
.venv/bin/python -m dtllm.tasks.gsm.reference.calibrate   # derived/reference/A/calibration.csv и calibration_summary.json
.venv/bin/pytest -q tests/tasks/gsm/test_evaluate.py tests/tasks/gsm/test_moncayo_reference.py
```

Точный эталон A (этап 3, 2026-12-20):

```
.venv/bin/python -m dtllm.tasks.gsm.exact.run --model both --chains all --time-limit 600 --workers 4   # derived/reference/A/exact/<model>/chain_NN.json (около 55 минут)
.venv/bin/python -m dtllm.tasks.gsm.exact.run --model moncayo --chains 16 19 --time-limit 1500          # выборочно (--skip-existing, --no-warm-start)
.venv/bin/python -m dtllm.tasks.gsm.exact.run_joint --workers 3                                         # без ветвления: оптимум доказан на 38 из 38 в обеих моделях, derived/reference/A/exact_joint/ (около 7 минут; docs/hybrid_solver.md)
.venv/bin/python -m dtllm.tasks.gsm.exact.summary                                                        # derived/reference/A/exact_summary.csv
.venv/bin/pytest -q tests/tasks/gsm/test_exact.py
```

Каркас агента, среда и эксперименты (объединение пакетов, 2026-12-20):

```
.venv/bin/pytest -q tests/core                                   # ядро: цикл агента, адаптер, изоляция core от tasks
.venv/bin/pytest -q tests/tasks/gsm/test_environment.py tests/tasks/gsm/test_baselines.py tests/tasks/gsm/test_toy_vectors.py
.venv/bin/python -m dtllm.tasks.gsm.agent_cli 01 --eval-model corrected --stub                  # эпизод на подставной модели (без API)
.venv/bin/python -m dtllm.tasks.gsm.agent_cli 07 --model vendor/name:free --evaluations 50      # живая модель (ключ из .env; --url, --user-agent, --request-timeout)
.venv/bin/python -m dtllm.tasks.gsm.experiment experiments/gsm/pilot_tune_stub.yaml             # derived/experiments/gsm/<run_id>/
```

Возмущённые копии, разбиение, эталоны копий, предрегистрация (этап 4, 2026-12-20; всё в фоне, каждый шаг возобновляемый):

```
.venv/bin/python -m dtllm.tasks.gsm.split assign        # распределение 38 цепей по частям (печать, без файлов)
nohup .venv/bin/python -m dtllm.tasks.gsm.split copies --workers 6 --time-limit 300 > log 2>&1 &   # копии с фильтром + эталон moncayo (94 ячейки)
nohup .venv/bin/python -m dtllm.tasks.gsm.split references --workers 6 --time-limit 300 > log 2>&1 &   # эталон corrected
.venv/bin/python -m dtllm.tasks.gsm.split summary       # derived/reference/A/perturbed_summary.csv, <closed>/test_summary.csv (для test печатаются только агрегаты)
.venv/bin/python -m dtllm.tasks.gsm.split finalize      # <closed>/manifest.json, experiments/gsm/split_A.yaml (sha256 манифеста)
.venv/bin/pytest -q tests/tasks/gsm/test_perturb.py tests/tasks/gsm/test_split.py tests/tasks/gsm/test_analysis.py
```

MCP-сервер цепей и драйвер эпизодов (этап 5, 2026-12-21):

```
.venv/bin/python -m dtllm.tasks.gsm.mcp_server --canon canon/A/chain_01.yaml --model moncayo --feedback on --tools graph --budget 50 --log derived/episodes/ep1.jsonl   # сервер по stdio (его запускает клиент; --log: новый файл)
.venv/bin/python -m dtllm.core.episodes.daemon --socket /tmp/dtllm-episodes.sock &                      # демон эпизодов (сокет по умолчанию тот же; DTLLM_EPISODES_SOCKET)
.venv/bin/python -m dtllm.tasks.gsm.episode_register --canon canon/A/chain_01.yaml --model moncayo --feedback on --tools graph --budget 50 --log derived/episodes/ep2.jsonl   # печатает токен
.venv/bin/python -m dtllm.core.episodes.ctl register --server-cmd '<команда сервера>' [--log PATH]      # то же без обёртки GSM
.venv/bin/python -m dtllm.core.episodes.call TOKEN tools                                                # агент: список инструментов
.venv/bin/python -m dtllm.core.episodes.call TOKEN get_summary '{}'                                     # агент: вызов инструмента
.venv/bin/python -m dtllm.core.episodes.ctl status | close TOKEN | shutdown                              # оркестратор
.venv/bin/pytest -q tests/core/mcp tests/tasks/gsm/test_mcp_server.py tests/tasks/gsm/test_mcp_e2e.py
```

Агенту выдаются только токен и команда `call`; путь канона, журналы и `DTLLM_CLOSED_DIR` ему не сообщать. Журнал сервера хранить вне видимости агента.

Простые методы и инфраструктура прогонов (этап 6а, 2026-12-21; пилот на tune проведён, доработка каркаса этап 6б: промпт v2, аудит v2, настройка при K = 30):

```
.venv/bin/python -m dtllm.tasks.gsm.baselines_tune --date ГГГГ-ММ-ДД --workers 6                 # настройка на tune, проверка на validation: derived/experiments/gsm/baselines_tune/<дата>/ (около 15 минут)
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_tune_example.yaml --run-id ID [--socket PATH]   # демон + эпизоды + манифест (derived/experiments/gsm/ID/episodes.json)
.venv/bin/python -m dtllm.tasks.gsm.runs.prompt --run-id ID --token TOKEN                         # готовый промпт субагента (шаблон tasks/gsm/prompts/agent_shell_v2.txt; --call-prefix КОМАНДА вместо интерпретатора и сокета)
.venv/bin/python -m dtllm.tasks.gsm.runs.collect --run-id ID                                      # журналы сервера -> records.jsonl, summary.md
.venv/bin/python -m dtllm.tasks.gsm.runs.audit --transcripts DIR --run-id ID [--call-prefix КОМАНДА] [--out audit_v2.json]   # транскрипты agent-*.jsonl -> audit.json: «доступ к данным» (недействителен) и «форма» (действителен, считается)
.venv/bin/python -m dtllm.tasks.gsm.runs.baselines experiments/gsm/plan_tune_example.yaml --run-id ID --tune-dir derived/experiments/gsm/baselines_tune/<дата>   # простые методы по плану (настройки для K плана обязательны, иначе ошибка; K = 30: 2026-12-21_k30)
.venv/bin/pytest -q tests/tasks/gsm/test_search.py tests/tasks/gsm/test_baselines_tune.py tests/tasks/gsm/test_runs.py
```

Для test (`part: test` в плане) всё, кроме токенов, пишется в `<closed>/runs/<run_id>/`; не печатать и не копировать оттуда стоимости и эталоны до заморозки. Субагенту выдаётся только промпт из `runs.prompt` (токен и команда `call`).

Каркас A-v2 (черновик 2026-12-21, решение `docs/harness_A_v2.md`; A-v1 заморожен и не меняется; без коммитов до решения пользователя):

```
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_pilot_tune_A_v2.yaml --dry-run                         # 60 эпизодов, шаблон agent_shell_v3, аудит v3
.venv/bin/python -m dtllm.tasks.gsm.runs.prompt --run-id ID --token TOKEN --call-prefix КОМАНДА [--template agent_shell_v3]   # без --template берётся шаблон манифеста
.venv/bin/python -m dtllm.tasks.gsm.runs.workflow_script --run-id ID --out-dir DIR --call-prefix КОМАНДА --slices 2         # JS workflow с токенами из манифеста (не через ответ модели)
.venv/bin/python -m dtllm.tasks.gsm.runs.audit --transcripts DIR --run-id ID --call-prefix КОМАНДА --rule v3 [--out audit_v3.json]   # --rule v2 по умолчанию; v3 не для test A-v1
.venv/bin/python -m dtllm.tasks.gsm.runs.collect --run-id ID --audit audit_v3.json
.venv/bin/pytest -q tests/tasks/gsm/test_a_v2.py
```

A-v2: скрытая стоимость (решение пользователя 2026-12-21, `docs/harness_A_v2.md`, раздел 7; режимы `cost_info`: `full` по умолчанию, как A-v1, побайтно; `form`; `hidden`; только с шаблоном `agent_shell_v4` и вариантами с обратной связью):

```
.venv/bin/python -m dtllm.tasks.gsm.mcp_server --canon canon/A/chain_01.yaml --budget 30 --cost-info hidden   # сервер без формул и коэффициентов (form: известна лишь форма w * sqrt(tau))
.venv/bin/python -m dtllm.tasks.gsm.episode_register --canon canon/A/chain_01.yaml --budget 30 --cost-info form   # то же при регистрации эпизода
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_pilot_tune_A_v2_hidden.yaml --dry-run     # 60 эпизодов (hidden и form) и блок простых методов; ключ плана cost_info у пункта
.venv/bin/python -m dtllm.tasks.gsm.runs.prompt --run-id ID --token TOKEN --call-prefix КОМАНДА                  # шаблон agent_shell_v4 берётся из манифеста; cost_info эпизода тоже
.venv/bin/pytest -q tests/tasks/gsm/test_cost_hidden.py
```

Новый test A-v2: волна копий v2 (2026-12-21; только test, закрытое содержимое в `~/digital_twin_closed/A/v2/`, файлы A-v1 не трогаются; черновик плана, предрегистрация не заморожена, прогон не запускать):

```
nohup .venv/bin/python -m dtllm.tasks.gsm.split copies --wave v2 --workers 6 --time-limit 300 > log 2>&1 &       # 60 свежих копий + эталон moncayo (возобновляемо)
nohup .venv/bin/python -m dtllm.tasks.gsm.split references --wave v2 --workers 6 --time-limit 300 > log 2>&1 &   # эталон corrected
.venv/bin/python -m dtllm.tasks.gsm.split summary --wave v2      # <closed>/v2/test_summary.csv (печатаются только агрегаты)
.venv/bin/python -m dtllm.tasks.gsm.split finalize --wave v2     # <closed>/v2/manifest.json, experiments/gsm/split_A_v2.yaml
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_test_A_v2.yaml --dry-run                   # ключ плана wave: v2
.venv/bin/pytest -q tests/tasks/gsm/test_wave_v2.py
```

Для шагов после prepare (audit, collect, episode_stats, analysis_report) при волне v2 задавать `DTLLM_CLOSED_DIR=~/digital_twin_closed/A/v2`.

План test A-v2 (решение 2026-12-21: оба режима стоимости, hidden и form; черновик, предрегистрация `docs/preregistration_A_v2.md` не заморожена, прогон не запускать; 768 эпизодов + 1824 запуска простых методов):

```
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_test_A_v2.yaml --dry-run
.venv/bin/python -m dtllm.tasks.gsm.analysis_report --run-id ID --p0-h1 0.25 --p0-h2 0.2   # H1–H3 по паре (модель × режим), для A-v1 и пилотов без режимов вывод прежний
.venv/bin/pytest -q tests/tasks/gsm/test_a_v2_modes.py                                      # анализ по режимам, аудит v3 (случай «вместо cd»)
```

Отладка на других каталогах: `--derived-dir DIR`, `--chains 05 07`, `--parts tune test`, `DTLLM_CLOSED_DIR=DIR`. Модули `split`, `perturb`, `analysis` и закрытая папка недоступны агенту (тест изоляции). **Про test в документах и отчётах только агрегаты**, числа по отдельным test-цепям не приводить.

Опыт D «текст задачи → модель → решатель» (`src/dtllm/tasks/optmodel/`, 2026-12-23): команды и правила в `docs/preregistration_D.md`; тестовые наборы IndustryOR и OptMATH не просматривать и не запускать до заморозки.

Python только из `.venv`. Закрытая папка: переменная `DTLLM_CLOSED_DIR` (по умолчанию `~/digital_twin_closed/A`).

Основной прогон на test (каркас A-v1, заморожен 2026-12-21; проведён 2026-12-21, отчёт `docs/report_A.md`; план `experiments/gsm/plan_test_A_v1.yaml`, предрегистрация `docs/preregistration_A.md`). Test не запускать и результаты не смотреть до коммита заморозки и тега `harness-A-v1`:

```
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_test_A_v1.yaml --dry-run        # сетка: 353 эпизода, ничего не регистрируется
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare experiments/gsm/plan_test_A_v1.yaml --run-id test_A_v1 --socket /private/tmp/dtllm-agent/episodes.sock
# эпизоды запускает оркестратор: субагенты Explore (haiku, sonnet), нейтральная команда /private/tmp/dtllm-agent/ep TOKEN, до 12 параллельно (два workflow по 6);
# промпт: .venv/bin/python -m dtllm.tasks.gsm.runs.prompt --run-id test_A_v1 --token TOKEN --call-prefix /private/tmp/dtllm-agent/ep
.venv/bin/python -m dtllm.tasks.gsm.runs.audit --transcripts DIR --run-id test_A_v1 --call-prefix /private/tmp/dtllm-agent/ep
.venv/bin/python -m dtllm.tasks.gsm.runs.collect --run-id test_A_v1                                  # записи в закрытую папку
.venv/bin/python -m dtllm.tasks.gsm.runs.baselines experiments/gsm/plan_test_A_v1.yaml --run-id test_A_v1 --tune-dir derived/experiments/gsm/baselines_tune/2026-12-21_k30
.venv/bin/python -m dtllm.tasks.gsm.runs.episode_stats --transcripts DIR --run-id test_A_v1      # токены и время эпизодов (L4) из транскриптов
.venv/bin/python -m dtllm.tasks.gsm.analysis_report --run-id test_A_v1                              # анализ в закрытую папку; --publish открывает test
```

Для tune и validation те же команды с открытым планом; итоговый анализ пилота: `analysis_report --run-id pilot2_tune_2026-12-21`. Модуль `analysis_report` (как `collect`, `baselines`) читает закрытую папку и агенту недоступен.

## Как вести документацию

- После заметного шага обновлять `docs/STATUS.md` (перенести пункт из «Предстоит» в «Сделано», дата в формате ГГГГ-ММ-ДД).
- Новые решения оформлять отдельным md с датой и статусом, по образцу `optimal_reference_sets.md`.
- Закрытые вопросы вычёркивать в чек-листе (`- [x]`), а не удалять.

## Известные расхождения

- Отчёт (PDF) в части B.9/E.1 предлагает стартовать с job shop (JSPLIB) и SimOpt/STARS. Решение от 2026-11-04 заменило это на A/B/C (наборы с доказанными оптимумами). Job shop, SimOpt, STARS остаются запасными семействами.
- В `optimal_reference_sets.md` есть ссылки на `datasets.md` и `jsplib.md`. Их в репозитории нет.
- `три_семейства_план.md` написан «по памяти»; точнее и новее `optimal_reference_sets.md` и `data/README.md`.
