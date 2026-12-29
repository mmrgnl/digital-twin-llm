# Семейство C: прогоны и анализ (этап C3)

Статус: 2026-12-22, инфраструктура проверена на искусственном мире единиц (`tests/tasks/ihtc/world.py`), живых агентов не запускали. Код: `src/dtllm/tasks/ihtc/runs/`, `analysis_report.py`, промпт `prompts/agent_shell_c1.txt`, план `experiments/ihtc/plan_pilot_tune_C.yaml`.

## Правила прогона

- Кластер анализа = задача, внутри среднее по повторам, модели отдельно. Разрыв `(стоимость − оптимум) / оптимум`, усечён на 100%.
- Итог эпизода: сданное; иначе лучшее допустимое из старта и оценённых (как `best_id` сервера и простые методы), так что без сдачи итог не хуже старта. `start_fallback`: сдачи нет и допустимых оценок нет. Стоимость пересчитывается независимо от журнала.
- Эпизод без единого вызова при имеющемся транскрипте не перезапускается, считается как старт (`no_call`). Без транскрипта (сбой запуска) тот же токен запускается повторно, всего до трёх попыток (попытки считает оркестратор); `collect` отказывает, пока в отчёте аудита есть эпизоды без транскрипта.
- Недействительные по аудиту v3 (доступ к данным) исключаются; обязателен второй расчёт с `--invalid-as-failure` (отдельные файлы). Эпизод с вызовами, но без транскрипта тоже недействителен. Для test `collect` требует отчёт аудита, `baselines` требует `--tune-dir`, тексты отмеченных вызовов пишутся только в закрытую папку.
- Гипотезы: H1 (доля задач с разрывом ≤ 5% выше `p0_h1`), H2 (то же на трудных, `p0_h2`), H3 (разрыв меньше, чем у лучшего на validation простого метода). Знаково-перестановочные односторонние критерии, α 0,025, Холм по H1–H3 внутри модели; «подтверждена» только если отвергнута и по Холму по всем моделям сразу (`decisions`). Пороги по умолчанию 0,5 и 0,2 фиксируются после пилота.

## Вторая версия каркаса (c2, 2026-12-22)

Причина: в пилоте `pilot_tune_C_2026-12-22` агенты тратили 3–5 оценок из 30 и сдавали. Что это даёт живым агентам, ещё не проверено.

- Ключ пункта плана `harness: {min_evaluations: int, batch: bool}` (по умолчанию 0 и false); `prepare` передаёт параметры серверу и пишет в манифест (`docs/family_C_env.md`).
- Шаблон `agent_shell_c2`: пакеты `evaluate_batch`, сдача после минимума оценок; правила доступа и формы те же (аудит v3). План с ним обязан задавать `batch: true` и `min_evaluations` не меньше 1.
- План пилота: `experiments/ihtc/plan_pilot2_tune_C.yaml` (40 эпизодов); порядок команд тот же, что ниже.
- `records.jsonl` и сводки: `rejected_submits` (отклонённые сдачи, в ошибки разбора не входят) и `batch_calls` (вызовы `evaluate_batch`).

## Обёртка команды агента (создаёт оркестратор; после перезагрузки заново)

```
mkdir -p -m 700 /private/tmp/dtllm-agent
cat > /private/tmp/dtllm-agent/epc <<'SH'
#!/bin/sh
DTLLM_EPISODES_SOCKET=/private/tmp/dtllm-agent/episodes.sock DTLLM_EPISODES_COMPACT=1 \
  exec /Users/pisarikmaksim/Documents/digital_twin_llm/.venv/bin/python -m dtllm.core.episodes.call "$@"
SH
chmod 700 /private/tmp/dtllm-agent/epc
```

`DTLLM_EPISODES_COMPACT=1` печатает ответы одной строкой без пробелов (меньше токенов); без переменной вывод прежний.

## Порядок пилота на tune (40 эпизодов)

Нужны построенное разбиение (`experiments/ihtc/split_C.yaml`, `docs/family_C_split.md`). `ID` = `pilot_tune_C_ДАТА`, `P` = `experiments/ihtc/plan_pilot_tune_C.yaml`, `DIR` для скриптов вне репозитория, `T` каталог транскриптов workflow.

```
.venv/bin/python -m dtllm.tasks.ihtc.baselines_tune --date 2026-12-22 --workers 2        # -> baselines_tune/2026-12-22_k30
.venv/bin/python -m dtllm.tasks.ihtc.runs.prepare P --dry-run                            # 40 эпизодов
.venv/bin/python -m dtllm.tasks.ihtc.runs.prepare P --run-id ID --socket /private/tmp/dtllm-agent/episodes.sock --lazy
.venv/bin/python -m dtllm.tasks.ihtc.runs.workflow_script --run-id ID --out-dir DIR --call-prefix /private/tmp/dtllm-agent/epc --slices 2 --model-id haiku=claude-haiku-5-5 --model-id sonnet=claude-sonnet-5-5
# запустить workflow-скрипты (субагенты Explore); один эпизод заново: runs.prompt --run-id ID --token=TOKEN --call-prefix /private/tmp/dtllm-agent/epc
.venv/bin/python -m dtllm.tasks.ihtc.runs.audit --transcripts T --run-id ID --call-prefix /private/tmp/dtllm-agent/epc --rule v3   # разобрать флажки и эпизоды без вызовов
# если в audit.json непуст episodes_without_transcript (до shutdown демона): по номеру эпизода взять токен из derived/experiments/ihtc/ID/episodes.json,
# .venv/bin/python -m dtllm.tasks.ihtc.runs.prompt --run-id ID --token=TOKEN --call-prefix /private/tmp/dtllm-agent/epc, запустить того же субагента (транскрипт в T) и повторить аудит.
DTLLM_EPISODES_SOCKET=/private/tmp/dtllm-agent/episodes.sock .venv/bin/python -m dtllm.core.episodes.ctl shutdown
.venv/bin/python -m dtllm.tasks.ihtc.runs.collect --run-id ID                            # после трёх неудачных попыток: --allow-missing-transcripts
.venv/bin/python -m dtllm.tasks.ihtc.runs.episode_stats --transcripts T --run-id ID
.venv/bin/python -m dtllm.tasks.ihtc.runs.baselines P --run-id ID --tune-dir derived/experiments/ihtc/baselines_tune/2026-12-22_k30 --workers 2
.venv/bin/python -m dtllm.tasks.ihtc.analysis_report --run-id ID --invalid-as-failure    # -> analysis_invalid_as_failure.*
.venv/bin/python -m dtllm.tasks.ihtc.analysis_report --run-id ID
```

Результаты: `derived/experiments/ihtc/ID/` (`records.jsonl`, `baseline_records.jsonl`, `analysis.md`). У test (`part: test`) всё, кроме токенов и чисел эпизодов, лежит в закрытой папке C (`DTLLM_CLOSED_DIR_C`); отчёт содержит только агрегаты и открывается `--publish` после заморозки и аудита. Компаратор H3 берётся из `best_method` настройки (`--baseline` перекрывает).

Тесты: `.venv/bin/pytest -q tests/tasks/ihtc/test_harness_c2.py tests/tasks/ihtc/test_runs_c3.py tests/tasks/ihtc/test_analysis_c3.py tests/core/mcp/test_call_output.py`.
