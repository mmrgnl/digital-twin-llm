# Семейство B (SALBP-1): команды этапов B1, B2 и B3

Описание постановки, наборов, эталонов и гипотез: `docs/family_B.md`. Всё выполняется из корня репозитория, Python только из `.venv`.

## Канон

```
.venv/bin/python -m dtllm.tasks.salbp.canon.convert --set scholl1993                    # 269 экземпляров -> canon/B/scholl1993/<граф>_c<такт>.yaml
.venv/bin/python -m dtllm.tasks.salbp.canon.convert --set otto2013_n20                  # 525 экземпляров -> canon/B/otto2013_n20/n20_<номер>.yaml
.venv/bin/python -m dtllm.tasks.salbp.canon.convert --set otto2013_n50 --limit 50       # первые N по номеру; наборы: otto2013_n20|n50|n50perm|n100|n1000
.venv/bin/python -m dtllm.tasks.salbp.canon.convert --set scholl1993 --out DIR          # другой корень вместо canon/B
```

Схема: `schemas/salbp_canon.schema.json`. Эталон (оптимум, границы) в канон не пишется. Конвертер детерминированный (повторный запуск даёт побайтно те же файлы).

## Эталоны

```
.venv/bin/python -m dtllm.tasks.salbp.exact.run --set scholl1993 --max-n 75 --time-limit 90 --workers 4     # малые Scholl (около 5 минут)
.venv/bin/python -m dtllm.tasks.salbp.exact.run --set scholl1993 --min-n 76 --time-limit 60 --workers 4     # крупные Scholl (до 30 минут, часть с зазором)
.venv/bin/python -m dtllm.tasks.salbp.exact.run --set otto2013_n20 --time-limit 20 --workers 4              # Otto n = 20
.venv/bin/python -m dtllm.tasks.salbp.exact.run --set scholl1993 --ids gunther_c41 --time-limit 600 --threads 4 --workers 1   # выборочно
.venv/bin/python -m dtllm.tasks.salbp.exact.summary --set scholl1993 otto2013_n20                           # derived/reference/B/exact_summary.csv + сверка с литературой
```

Результаты: `derived/reference/B/exact/<набор>/<экземпляр>.json` (назначение, статус `OPTIMAL`/`FEASIBLE`, границы, версия решателя, дата), `derived/reference/B/exact_summary.csv` (вне git). Ключи: `--skip-existing` (возобновление), `--ids`, `--min-n`, `--max-n`, `--limit`, `--threads` (потоков CP-SAT на экземпляр).

## Выбор, разбиение, копии (B2)

Перенос эталонов, сводки и журналов test-оригиналов из derived/ в закрытую папку: `.venv/bin/python -m dtllm.tasks.salbp.split seal` (идемпотентно; запускать после B1 и до `finalize`).

Закрытая папка B: `DTLLM_CLOSED_DIR_B` (по умолчанию `~/digital_twin_closed/B`; seeds.json с правами 0600, папка 0700). Открытые копии и их эталоны: `derived/canon/B_perturbed/`, `derived/reference/B/exact_perturbed/` (вне git). Требуются эталоны B1 (`derived/reference/B/exact_summary.csv`).

```
.venv/bin/python -m dtllm.tasks.salbp.split assign                          # 40 исходных экземпляров и разбиение по графу (печать, без файлов)
.venv/bin/python -m dtllm.tasks.salbp.split copies --workers 5 --time-limit 60   # копии с фильтром + эталон CP-SAT (около 5 минут; возобновляемо; --parts, --units для отладки)
.venv/bin/python -m dtllm.tasks.salbp.split summary                         # derived/reference/B/perturbed_summary.csv (без test), <closed>/test_summary.csv; для test печатаются только агрегаты
.venv/bin/python -m dtllm.tasks.salbp.split finalize                        # <closed>/manifest.json (sha256 оригиналов и копий) и experiments/salbp/split_B.yaml
```

Публичный итог: `experiments/salbp/split_B.yaml` (части, свойства единиц, открытые копии с seed-ами, `manifest_sha256`; ключи test-единиц нейтральные `t-xxxxxxxx`, соответствие в `<закрытая папка B>/public_ids.json`; для готового файла `split rekey`). Про test в документах и отчётах только агрегаты; `units.list_units` отказывает для части test.

## Среда и MCP-сервер (B2)

```
.venv/bin/python -m dtllm.tasks.salbp.mcp_server --canon canon/B/scholl1993/jackson_c10.yaml --feedback on --tools graph --budget 50 --log derived/episodes/b1.jsonl   # сервер по stdio (его запускает клиент; --log: новый файл)
.venv/bin/python -m dtllm.core.episodes.daemon --socket /tmp/dtllm-episodes.sock &                          # демон эпизодов (общий с A)
.venv/bin/python -m dtllm.tasks.salbp.episode_register --canon canon/B/scholl1993/jackson_c10.yaml --feedback on --tools graph --budget 50 --log derived/episodes/b2.jsonl   # печатает токен
.venv/bin/python -m dtllm.core.episodes.call TOKEN get_summary '{}'                                         # агент: вызов инструмента
.venv/bin/python -m dtllm.core.episodes.call TOKEN evaluate '{"assignment": {"1": 1, "2": 1}}'              # решение: {id задачи: станция}
```

Агенту выдаются только токен и команда `call`; путь канона, журналы и закрытую папку ему не сообщать. В Python: `SalbpEnvironment(inst, feedback=True, tools="graph", budget=K)` (в процессе) и `salbp_mcp_environment(canon, ..., budget=K)` (поверх MCP-сервера) для `dtllm.core.harness.run_episode`.

## Простые методы (B2)

```
.venv/bin/python -m dtllm.tasks.salbp.baselines_tune --date ГГГГ-ММ-ДД --workers 5     # настройка на tune, проверка на validation: derived/experiments/salbp/baselines_tune/<дата>/ (около 2 минут)
```

Методы: `priority_rules`, `random_priority`, `local_search`, `simulated_annealing` (`search/`; запуск одного метода: `run_method(inst, "random_priority", K, seed=0, params={...})`).

## Прогоны агентов, простые методы по плану, анализ (B3)

Описание определений (успех H1, H2 для B, H3, копии `memory_only`, метрики L1–L4) и модулей: `docs/family_B.md`, раздел 14. Формат плана: `src/dtllm/tasks/salbp/runs/plan.py` (ключи как у A без `eval_models`); пилот: `plan_pilot_tune_B.yaml` (tune, все 27 единиц, V3, K = 30, haiku и sonnet, 54 эпизода). Промпт `src/dtllm/tasks/salbp/prompts/agent_shell_b1.txt`.

```
.venv/bin/python -m dtllm.tasks.salbp.baselines_tune --ks 30 --date 2026-12-21_k30                                        # настройки простых методов для K = 30 (обязательны для runs.baselines; около 1 минуты)
.venv/bin/python -m dtllm.tasks.salbp.runs.prepare experiments/salbp/plan_pilot_tune_B.yaml --dry-run                    # сетка плана: числа эпизодов и единиц, ничего не создаёт
.venv/bin/python -m dtllm.tasks.salbp.runs.prepare experiments/salbp/plan_pilot_tune_B.yaml --run-id ID [--socket PATH]   # демон + эпизоды + манифест derived/experiments/salbp/ID/episodes.json
.venv/bin/python -m dtllm.tasks.salbp.runs.prompt --run-id ID --token TOKEN [--call-prefix /private/tmp/dtllm-agent/ep]   # промпт субагента
.venv/bin/python -m dtllm.tasks.salbp.runs.workflow_script --run-id ID --out-dir DIR --call-prefix /private/tmp/dtllm-agent/ep --slices 2   # JS workflow с токенами из манифеста
# эпизоды запускает оркестратор; после них:
.venv/bin/python -m dtllm.tasks.salbp.runs.audit --transcripts DIR --run-id ID --call-prefix /private/tmp/dtllm-agent/ep --rule v3        # audit.json: доступ к данным (недействителен) и форма (действителен, считается)
.venv/bin/python -m dtllm.tasks.salbp.runs.collect --run-id ID                                                            # records.jsonl, summary.md
.venv/bin/python -m dtllm.tasks.salbp.runs.baselines experiments/salbp/plan_pilot_tune_B.yaml --run-id ID --tune-dir derived/experiments/salbp/baselines_tune/2026-12-21_k30
.venv/bin/python -m dtllm.tasks.salbp.runs.episode_stats --transcripts DIR --run-id ID                                    # токены и время (L4)
.venv/bin/python -m dtllm.tasks.salbp.analysis_report --run-id ID [--baseline random_priority] [--p0-h1 0.5] [--p0-h2 0.2]  # analysis.md и analysis.json
```

Для test (`part: test` в плане) всё, кроме токенов, пишется в `<закрытая папка B>/runs/<run_id>/`; в `derived/` числа и единицы не попадают; `analysis_report --publish` открывает результат. До заморозки каркаса B и тега test не запускать.

## Подготовка к заморозке и test (B4)

Черновик предрегистрации: `docs/preregistration_B.md` (там же полный порядок прогона). Test не запускать до решения пользователя и заморозки.

```
.venv/bin/python -m dtllm.tasks.salbp.runs.prepare experiments/salbp/plan_test_B.yaml --dry-run      # 352 эпизода
.venv/bin/python -m dtllm.tasks.salbp.runs.prepare <план> --run-id ID --socket PATH --lazy           # отложенный старт серверов
.venv/bin/python -m dtllm.tasks.salbp.runs.workflow_script --run-id ID --out-dir DIR --call-prefix КОМАНДА --slices 4 \
    --model-id haiku=claude-haiku-5-5 --model-id sonnet=claude-sonnet-5-5
.venv/bin/python -m dtllm.tasks.salbp.diagnostics memory-risk                        # tune и validation; --test-aggregate: один агрегат
.venv/bin/python -m dtllm.tasks.salbp.diagnostics bound-stops --run-id ID            # остановки на нижней границе (открытые прогоны)
.venv/bin/python -m dtllm.tasks.salbp.diagnostics memory-prompt --out experiments/salbp/memory_check_tune.txt   # только файл, модель не вызывается
```

## Тесты

```
.venv/bin/pytest -q tests/tasks/salbp
.venv/bin/pytest -q                       # весь набор
```
