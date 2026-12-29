# Семейство C: среда агента и MCP-сервер (этап C2a)

Статус: 2026-12-22. Постановка задачи: `docs/family_C.md`. Код: `src/dtllm/tasks/ihtc/` (`mcp_server/`, `environment.py`, `mcp_env.py`, `mcp_command.py`, `episode_register.py`, `prompts/system_v1.txt`). Шаблоны промпта субагента: `prompts/agent_shell_c1.txt`, `agent_shell_c2.txt` (`docs/family_C_runs.md`).

## Правила эпизода

- Агент решает только по пациентам (брать ли необязательного, день, палата, операционная). Медсестёр расставляет программа (`model.nursing.evaluate_plan`, детерминированно).
- Общий старт (`model.start.start_plan`) с начала является рабочим и лучшим решением (id `start`), бюджета не тратит, его можно сдать.
- Бюджет K: каждый вызов `evaluate` списывает 1, в том числе при неверных аргументах и недопустимом решении. После исчерпания `evaluate` отклоняется, чтение и `submit` доступны. После `submit` эпизод закрыт.
- Дни с 0, идентификаторы пациентов, палат, операционных, хирургов и медсестёр из экземпляра. Имя экземпляра, путь, эталон, доказанность и время расчёта агенту не отдаются; в ответах нет ничего случайного, одинаковые вызовы дают те же байты.

## Инструменты

Таблицы имеют вид `{"columns": [...], "rows": [[...]]}`.

| Инструмент | Вид | Аргументы | Ответ |
|---|---|---|---|
| `get_problem` | read | нет | вся задача: `days`, `shifts`, `age_groups`, `weights`, таблицы `rooms`, `theaters`, `surgeons` (минуты по дням), `occupants`, `patients`, `rules`, `start` (стоимость и назначения), `budget` |
| `get_nurses` | read | нет | медсестра, квалификация, смены строкой `день.номер_смены:предел_нагрузки` |
| `get_plan` | read | `which`: `current`, `best` (по умолчанию), `start`, id | `cost` и `breakdown` (или нарушения), назначения, люди в палатах по дням, минуты операционных и хирургов по дням |
| `history` | read | нет | id, допустимость, стоимость всех оценённых решений и старта |
| `evaluate` | evaluate | `base`: `best` (по умолчанию), `current`, `start`, id; `changes`: непустой список | см. ниже |
| `submit` | finish | `solution_id` | только `start` или оценённое допустимое; в каркасе называется `finish` |

`changes`: элементы `{patient, day?, room?, theater?}` или `{patient, skip: true}`. Пропущенные поля берутся из `base`; если пациента в `base` нет, нужны все три. Полный план задаётся изменениями по всем пациентам. `current` это последнее оценённое решение.

В `patients` колонки `skill` и `load` это строки: по цифре на смену подряд с первой смены пребывания (если значения больше 9, список чисел). `age` это номер в `age_groups`, `bad_rooms` несовместимые палаты через пробел.

### Ответ `evaluate`

- Допустимое: `solution_id`, `base`, `cost`, `vs_base`, `vs_best` (к лучшему до этой оценки; минус означает улучшение; `vs_base` равно `null`, если `base` недопустимо), `best_id`, `best_cost`, `budget_remaining`, `breakdown` (8 видов: количество, вес, сумма), `sources` (крупнейшие источники каждого вида, не более 4: вид, день, палата, операционная, хирург или медсестра, люди, количество, штраф), `sources_rest_sum` (штраф вне списка).
- Недопустимое: без стоимости; `violations_total`, `violations_by_kind`, `violations` (вид, день, где, кто, превышение; не более 30 строк), `violations_omitted`.
- Не длиннее 2500 знаков компактного JSON: при нужде списки укорачиваются (проверено на задачах до 15 пациентов).

Разложение на источники (`mcp_server/diagnose.py`) повторяет обход оценщика; суммы по видам совпадают с `model.evaluate` (тест на случайных планах).

## Каркас c2: минимум оценок и пакетная оценка (2026-12-22)

По умолчанию выключено; без этих параметров ответы, описания инструментов и журнал побайтно те же, что у c1 (снимок в `tests/tasks/ihtc/test_harness_c2.py`). Параметры есть у сервера, `episode_register`, `mcp_env` и `IhtcEnvironment`.

- `--min-evaluations N` (0..K): `submit` отклоняется, пока списано меньше N оценок: эпизод не закрывается, бюджет не тратится, в тексте ошибки расход, остаток и лучшее решение; в журнале `rejected_submit`. При исчерпанном бюджете сдача принимается всегда. Правило показано в `get_problem.budget` и описании `submit` только при N > 0.
- `--batch`: инструмент `evaluate_batch` с аргументами `base` (по умолчанию `best`, фиксируется на начало вызова) и `candidates` (от 1 до 10 списков `changes`). Каждый кандидат списывает 1; лишние сверх остатка перечислены в `not_evaluated`. Неверный кандидат списывает 1 и получает `error`; неверный вызов целиком (нет `candidates`, больше 10, неизвестная `base`) списывает 1. Уже оценённый план помечен `already_evaluated_as`, расчёт не повторяется.
- Ответ: `results` (номер `n`, id, `cost` и `vs_base` либо `violations_by_kind` и до 3 строк `violations`), `best_candidate` (разложение и источники лучшего допустимого в вызове), `best_id`, `best_cost`, `budget_remaining`. Не длиннее 4500 знаков: при нужде урезаются источники и строки нарушений.
- Журнал: по записи `call` на кандидата с полями как у `evaluate`, плюс `batch` и `candidate`.
- Каркас в процессе (`core.harness`) считает пакет за одну свою оценку; бюджет эпизода всё равно считает сервер. Пилоты идут через shell.

## Размеры и время (замер 2026-12-22)

| Задача | Пациентов | `get_problem`, знаков | то же через `call` (indent=2) | `get_nurses` |
|---|---:|---:|---:|---:|
| small01 | 10 | 3788 | 6720 | 597 |
| small02 | 15 | 4365 | 8137 | 619 |
| сгенерированная, 3 палаты | 14 | 4270 | 7896 | 863 |

Оценка обычно занимает доли секунды; на сгенерированной задаче наибольшее 1,5 с, по замерам этапа C2 (`family_C.md`, раздел 12) до 13 с. Таймаутов ожидания ответа в `core` (клиент MCP, демон, `call`) нет, долгая оценка не обрывается.

## Запуск

```
.venv/bin/python -m dtllm.tasks.ihtc.mcp_server --canon canon/C/toy.yaml --budget 30 --log derived/episodes/c1.jsonl   # stdio
.venv/bin/python -m dtllm.core.episodes.daemon --socket /tmp/dtllm-episodes.sock &
.venv/bin/python -m dtllm.tasks.ihtc.episode_register --canon canon/C/toy.yaml --budget 30 --log derived/episodes/c2.jsonl   # печатает токен
.venv/bin/pytest -q tests/tasks/ihtc/test_mcp_server.py tests/tasks/ihtc/test_mcp_e2e.py tests/tasks/ihtc/test_environment.py
```

Журнал сервера (JSONL, новый файл): полные решения с медсёстрами, стоимости, нарушения, `nursing_proven`, `eval_seconds`. Агенту путь к нему не сообщать.

## Пример короткого эпизода на toy

```
$ python -m dtllm.core.episodes.call TOKEN get_problem
  ... "start": {"solution_id": "start", "feasible": true, "cost": 281, "assignments": {...}} ...
$ python -m dtllm.core.episodes.call TOKEN evaluate '{"changes": [{"patient": "p0", "skip": true}]}'
  {"solution_id": "sol1", "base": "start", "feasible": true, "cost": 574, "vs_base": 293, "vs_best": 293,
   "best_id": "start", "best_cost": 281, "budget_remaining": 29,
   "breakdown": {... ["ElectiveUnscheduledPatients", 1, 300, 300] ...},
   "sources": {... ["ElectiveUnscheduledPatients", null, null, "p0", 1, 300], ["OpenOperatingTheater", 1, "t0", "p3 p5", 1, 50] ...},
   "sources_rest_sum": 22}
$ python -m dtllm.core.episodes.call TOKEN submit '{"solution_id": "start"}'
  {"submitted": "start", "cost": 281, "episode": "closed"}
```
