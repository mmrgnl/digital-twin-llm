# Архитектура кода (семейство A, проект MCP-агента)

Статус: рабочая спецификация, 2026-12-20. Общая для всех этапов `docs/plan_mcp_agent.md`. Код пишется по ней; если реализация вынуждает отступить, отступление записывается сюда.

Модели агентов (по транскриптам эпизодов): Haiku 5.5 = `claude-haiku-5-5`, Sonnet 5.5 = `claude-sonnet-5-5`.

## Окружение

- Python 3.12 в `.venv` (создаётся `uv venv --python /usr/local/bin/python3.12 .venv`). Зависимости в `pyproject.toml`, lock-файл `uv.lock`. Запуск: `.venv/bin/python`, тесты `.venv/bin/pytest`.
- Один пакет `dtllm` в `src/dtllm/` (сборка hatchling), тесты в `tests/` (зеркалят `src/`), схемы в `schemas/`, канон в `canon/A/`, эксперименты в `experiments/<семейство>/`.
- Производные данные (эталоны, журналы, прогоны) — в `derived/` (вне git). Закрытая часть (манифест test, приватные seed-ы, эталоны закрытых копий) — **вне репозитория**, в `~/digital_twin_closed/A/`. Код читает её путь из переменной окружения `DTLLM_CLOSED_DIR` (`dtllm.core.paths.closed_dir()`, папку не создаёт); агенту и MCP-серверу этот путь не передаётся.
- Исходные данные `data/` только читать.
- Фактические версии (снимок 2026-12-20, `uv.lock`): Python 3.12.0, highspy 1.16.1, mcp 2.4.0, ortools 9.15.6755, xlrd 2.0.2, pandas 3.1.2, numpy 2.5.5, scipy 1.18.1, networkx 3.7, pyyaml 6.0.5, jsonschema 4.26.0, anthropic 2.23.0, openai 3.74.1, pytest 9.2.0.

## Структура пакета: core + tasks

Принцип: общий каркас в `core/` одинаков для всех цифровых двойников; всё про конкретный двойник (семейство задач) лежит в `tasks/<семейство>/`; каждый эксперимент — в своей папке `experiments/<семейство>/`. `dtllm.core` не импортирует `dtllm.tasks` и не содержит предметных слов (stage, SI, chain, Willems, Moncayo): проверяет `tests/core/test_isolation.py` по исходникам.

| Модуль | Назначение |
|---|---|
| `dtllm.core.budget` | `Budget` (лимиты: оценки, чтения, вызовы модели, время, токены), `Counters` |
| `dtllm.core.environment` | Протокол среды `Environment`, `ToolSpec` (имя, описание, JSON Schema, вид `read` / `evaluate` / `finish`), `ToolError` |
| `dtllm.core.harness` | `run_episode(env, model, budget, telemetry)`: цикл агента, бюджет по видам инструментов, `EpisodeResult` |
| `dtllm.core.llm.base` | `AgentModel`, `AgentReply`, `ScriptedStub` |
| `dtllm.core.llm.openai_compat` | `OpenAICompatModel`: urllib, повторы 429/5xx, `.env`, `--url`, `--user-agent`, таймаут запроса; ключ не логируется |
| `dtllm.core.telemetry` | Журнал JSONL (новый файл на эпизод, поля с ключами маскируются) |
| `dtllm.core.config` | Загрузка YAML-конфига эксперимента, `Budget` из конфига, `derived/experiments/<семейство>/<run_id>/` |
| `dtllm.core.paths` | `REPO_ROOT`, `DERIVED_DIR`, `closed_dir()` |
| `dtllm.tasks.gsm.paths` | Пути данных A (`DATA_A_DIR`, `WILLEMS_XLS`, `CANON_A_DIR`, `SCHEMAS_DIR`) и реэкспорт общих |
| `dtllm.tasks.gsm.canon.convert` | `.xls` Willems → `canon/A/chain_NN.yaml` (+ хэш источника) |
| `dtllm.tasks.gsm.canon.load` | Загрузка и проверка канона по `schemas/canon_chain.schema.json` |
| `dtllm.tasks.gsm.model.derived` | Производные величины в двух режимах агрегации |
| `dtllm.tasks.gsm.model.evaluate` | Оценщик: стоимость, допустимость, нарушения |
| `dtllm.tasks.gsm.reference.moncayo` | Парсер логов Gurobi всех групп прогонов → снимки решений |
| `dtllm.tasks.gsm.reference.calibrate` | Калибровка оценщика по логам |
| `dtllm.tasks.gsm.exact` | Точный солвер (HiGHS) в двух моделях: `milp`, `run`, `summary` |
| `dtllm.tasks.gsm.environment` | `GsmEnvironment(chain, model)`: среда агента, реализует протокол core |
| `dtllm.tasks.gsm.prompts/system_v1.txt` | Системный промпт (без чисел и имён конкретных цепей) |
| `dtllm.tasks.gsm.baselines` | Общий старт и три локальных поиска (`single`, `block`, `random_block`) с равным бюджетом K |
| `dtllm.tasks.gsm.agent_cli` | Эпизод агента по номеру цепи и модели оценки |
| `dtllm.tasks.gsm.experiment` | Запуск эксперимента по YAML-конфигу (специфика A) |
| `dtllm.tasks.gsm.perturb` | Этап 4: `perturb_chain(chain_dict, seed, params)`, `PerturbParams` (с версией), seed-ы, фильтр копий `check_copy` |
| `dtllm.tasks.gsm.split` | Этап 4 (недоступен агенту): `assign` (разбиение 38 цепей), `pipeline` (копии, эталоны, сводки, манифест), CLI `python -m dtllm.tasks.gsm.split` |
| `dtllm.tasks.gsm.analysis` | Этап 4: подсчёт H1/H2/H3 по записям прогонов (`RunRecord`, `UnitReference`), критерии и поправка Холма |
| `dtllm.core.mcp` | Этап 5: общий MCP-клиент по stdio (`ServerCommand`, `McpConnection`, `SyncMcpClient`) и `McpEnvironment` (протокол среды поверх MCP; вид инструмента из `_meta["dtllm/kind"]` или конфигурации) |
| `dtllm.core.episodes` | Этап 5: драйвер эпизодов для агентов с одним shell: `daemon`, `ctl`, `call`, `protocol` |
| `dtllm.tasks.gsm.mcp_server` | Этап 5: MCP-сервер цепей (`mcp` v2, `MCPServer`, stdio): `episode` (логика, бюджет), `tools` (описания), `journal`, `server` (CLI) |
| `dtllm.tasks.gsm.mcp_command` / `mcp_env` / `episode_register` | Этап 5: команда запуска сервера, `gsm_mcp_environment(...)`, обёртка регистрации эпизода в демоне |
| `dtllm.tasks.gsm.search` | Этап 6а: простые методы с бюджетом K (`run_method`), `repair`, `BudgetedEvaluator`, параметры методов (`params`), релаксация (`relaxation`) |
| `dtllm.tasks.gsm.baselines_tune` | Этап 6а: настройка простых методов на tune, проверка на validation, выбор лучшего для H3 |
| `dtllm.tasks.gsm.runs` | Этап 6а: инфраструктура прогонов агентов: `plan`, `variants`, `units`, `prepare`, `prompt`, `collect`, `audit`, `baselines`, `scoring` |
| `dtllm.tasks.gsm.prompts/agent_shell_v2.txt` | Промпт субагента только с shell (без чисел и имён цепей), по умолчанию с этапа 6б; `agent_shell_v1.txt` оставлен для истории пилота |

### Протокол среды (`dtllm.core.environment.Environment`)

- `task_id`, `prompt_version` (свойства); `system_prompt() -> str`;
- `brief() -> dict`: короткая сводка для первого сообщения агенту (без эталона);
- `tool_specs() -> list[ToolSpec]`: инструменты задачи; ровно один вида `finish` с именем `finish`;
- `call(name, arguments) -> dict`: исполнение инструмента; неверные аргументы дают `ToolError`, текст ошибки возвращается агенту;
- `best() -> (score | None, solution | None)`: лучшее допустимое решение за эпизод.

Вид инструмента определяет счётчик бюджета: `evaluate` списывает `max_evaluations` за **каждый** вызов, в том числе с неверными аргументами и недопустимым решением (правило плана, этап 5); `read` списывает `max_reads`; `finish` ничего не списывает и завершает эпизод. Каждый ответ модели списывает `max_model_calls`, токены из ответа API идут в `max_tokens`. Если эпизод закончился без `finish` (бюджет, время), засчитывается `best()`. Неизвестный инструмент: ошибка в историю, списывается только вызов модели.

Инструменты GSM (имена как у прототипа коллег): `get_case_summary`, `get_stage_neighborhood`, `get_current_solution` (read); `propose_solution` (evaluate; аргумент `stages: {id: {si, s}}`); `finish`. Недопустимое решение: вердикт с нарушениями `{constraint, stage|arc, amount}` и `cost: null`. В сводке стадии: время, коэффициент `coef` модели, клиентский предел, `max_net_lead_time` (только в модели `moncayo`), `max_path_time`.

### Каталог эксперимента

`experiments/<семейство>/README.md` описывает формат конфига; результаты: `derived/experiments/<семейство>/<run_id>/` (`config.yaml`, `agent/`, `baselines/`, `summary.json`). Каталог прогона создаётся заново, существующий не перезаписывается.

### MCP-сервер цепей и драйвер эпизодов (этап 5, 2026-12-21)

Запуск сервера (отдельный процесс, stdio): `python -m dtllm.tasks.gsm.mcp_server --canon PATH --model moncayo|corrected --feedback on|off --tools graph|flat --budget K [--log PATH]`. Сервер читает только один файл канона (оригинал из `canon/A` или копию) и не импортирует `split`, `perturb`, `reference`, `exact`, `analysis`, `closed_dir` (тест по исходникам и по загруженным модулям). Эталоны и `DTLLM_CLOSED_DIR` ему не передаются.

Инструменты (вид в `_meta["dtllm/kind"]`; список зависит от `--tools`):

| Инструмент | Вид | Режим | Что делает |
|---|---|---|---|
| `get_summary` | read | оба | число стадий и дуг, источники и стоки (первые 50 id), описание модели и ограничений словами и формулами без чисел цепи (в `moncayo` явно граница `tau_j <= max_time_j - T_j` у стадий с предшественниками, поле `constraint_mode`), обратная связь, бюджет |
| `list_stages` | read | graph | страницы ≤200, фильтры: `only` (source/sink), `min_depth`/`max_depth` (по `rel_depth`), `id_prefix` |
| `get_stage(id)` | read | graph | сырые параметры, `max_time`, `coef`, диапазоны `S_range`, `SI_range` (null у источника), `tau_max` (только `moncayo`), флаги источник/сток, число соседей |
| `get_neighbors(id)` | read | graph | предшественники и преемники |
| `get_subgraph(id, depth<=3, limit<=200)` | read | graph | узлы с расстоянием и дуги между ними (в обе стороны), флаг `truncated` |
| `get_instance(offset, limit)` | read | flat | плоский поток: все стадии (`type=stage`, те же поля, что `get_stage`), затем все дуги (`type=arc`), страницы ≤200 |
| `get_current(offset, limit)` | read | оба | рабочее решение страницами, `solution_id` (null у общего старта) |
| `reset` | read | оба | рабочее решение = общий старт (`tasks/gsm/baselines.common_start`); бюджет не списывает |
| `best_so_far` | read | оба | `feedback on`: лучшее оценённое допустимое (id и стоимость); `feedback off`: последнее оценённое допустимое (`basis: last_feasible`), стоимость не отдаётся |
| `evaluate(S, SI)` | evaluate | оба | полное решение (целые); рабочее решение становится этим кандидатом |
| `evaluate_patch(changes)` | evaluate | оба | `changes = {id: {"S": int, "SI": int}}` (достаточно одного ключа) поверх рабочего решения; результат становится рабочим решением |
| `submit(solution_id)` | finish | оба | только id оценённого допустимого решения; после успеха эпизод закрыт |

Правила бюджета K (вызовы `evaluate` и `evaluate_patch`): списывается каждый вызов, включая недопустимые решения, неверные аргументы, неверную схему, неизвестную стадию в патче. Для этого `ChainServer` переопределяет `list_tools` и `call_tool` у `MCPServer`: стандартная проверка схемы отклонила бы неверный вызов до обработчика, не списав бюджет. Исчерпанный бюджет: ответ-ошибка «бюджет исчерпан» (не списывает, журналируется). Чтение и `reset` бюджет сервера не списывают (чтения лимитирует каркас: `max_reads`). После `submit` все инструменты возвращают ошибку «Эпизод закрыт». Ответ `evaluate*`: `solution_id` (`sol1`, `sol2`, ...; получают и недопустимые), `feasible`, `budget_remaining`; при `feedback on` и допустимом решении `cost`; при недопустимом `violations` (до 200: `constraint`, `stage` или `arc`, `amount`, иногда `var`) и `violations_total`, без стоимости; при `feedback off` только допустимо/нет.

Отступление от формулировки плана: при `feedback off` `best_so_far` не может отдавать «лучшее» по стоимости, иначе пара `evaluate` + `best_so_far` превращается в оракул сравнения стоимостей. Отдаётся последнее оценённое допустимое.

Скрыто от агента: `source` (файл Willems, sha256, листы), `parent_chain`, `perturbation`, `seed_id`, `chain_id`, путь и имя файла канона, эталоны, разбиение, закрытая папка. Ответы содержат только параметры самой цепи (id стадий, сырые поля, производные). Тест подставляет канон копии с этими полями и проверяет ответы всех инструментов по ключам и подстрокам.

Журнал JSONL (`--log`, новый файл, существующий не перезаписывается; читает оркестратор, агент пути не знает): `episode_start` (режимы, бюджет, sha256 и путь канона), `call` на каждый вызов (`ts`, `t`, `tool`, `kind`, нормализованные `arguments` с отсортированными ключами, `is_error`, `charged`, `result` как его увидел агент, `budget_remaining`, для оценок ещё `solution_id`, полное `solution` {S, SI}, `internal_cost` в модели сервера и `violations_total`), `episode_end` (`reason`: `submitted`/`closed`, `submitted`, `best_id`, `best_internal_cost`, `evaluations_used`). Стоимость в обеих моделях считает оркестратор по `solution` из журнала; `internal_cost` лишь справка.

`McpEnvironment` (`core/mcp/environment.py`): команда запуска сервера передаётся снаружи (`ServerCommand` или список argv); цикл asyncio идёт в фоновом потоке; инструменты и их вид берутся у сервера (`_meta["dtllm/kind"]`, запасной путь — `kinds` из конфигурации задачи, затем `read_only_hint`); ошибка сервера (`is_error`) становится `ToolError`. Серверный инструмент вида `finish` показывается агенту как `finish` с теми же аргументами (каркас требует имя `finish`). Каркас перед остановкой вызывает необязательный метод среды `finalize(arguments)`; `McpEnvironment.finalize` вызывает серверный `submit`; отказ сервера возвращается агенту как ошибка, эпизод продолжается. `best()` берёт ответ служебного инструмента `best_tool` (для цепей `best_so_far`), снятый до завершения. Сборка для цепей: `tasks.gsm.mcp_env.gsm_mcp_environment(canon, model=, feedback=, tools=, budget=, log=)`, промпт `prompts/system_mcp_v1.txt` (версия `gsm-mcp-system-v1`, предварительный: этап 6 может заменить).

Драйвер эпизодов (`core/episodes`, для агентов с одним shell, например субагентов Claude Code):
- `python -m dtllm.core.episodes.daemon --socket PATH` держит открытые MCP-сессии; сокет unix, права 0600; путь по умолчанию `/tmp/dtllm-episodes.sock` или переменная `DTLLM_EPISODES_SOCKET`.
- Оркестратор: `python -m dtllm.core.episodes.ctl register --socket PATH --server-cmd '<команда сервера>' [--log PATH]` печатает токен (`secrets.token_urlsafe(24)`); `ctl close TOKEN`, `ctl status` (короткие необратимые id вместо токенов), `ctl ping`, `ctl shutdown`. `--log` задаёт журнал трафика драйвера (JSONL, токена в нём нет). Для цепей: `python -m dtllm.tasks.gsm.episode_register --canon ... --model ... --feedback ... --tools ... --budget K --log LOG [--socket PATH]`: журнал сервера `LOG`, журнал драйвера `LOG` с суффиксом `.driver.jsonl`.
- Агент вызывает только `python -m dtllm.core.episodes.call TOKEN tools` (имя, описание, схема, вид каждого инструмента) и `python -m dtllm.core.episodes.call TOKEN <tool> '<json>'`. Ответ: JSON инструмента; ошибка инструмента или демона: `{"error": ...}` и код 1; неверный JSON аргументов: код 2. `call` знает токен и сокет; путь канона, журнала и закрытой папки в его ответах не встречаются (тест). Дочерний сервер получает безопасный минимум окружения (без `DTLLM_CLOSED_DIR`).
- Протокол демона: одна JSON-строка запроса и ответа по сокету, операции `ping`, `register`, `tools`, `call`, `close`, `status`, `shutdown`. Вызовы одной сессии сериализуются.
- Ограничение: демон и `call` защищают от случайного раскрытия, а не от злонамеренного агента с shell под тем же пользователем ОС: такой агент способен прочитать командную строку процесса сервера (`ps`) и сам вызвать `ctl register`. Для основных прогонов агент не должен иметь доступа к `ps` и к файлам репозитория помимо `call`, либо демон надо запускать под другим пользователем.
- Путь в промпте: отрисованный промпт содержит абсолютный путь интерпретатора (корень репозитория) и путь сокета, то есть выдаёт агенту ссылку на корень репозитория; изоляция держится на запрете в тексте и на аудите. Меры: для основных прогонов передавать `--python` (в `prompt` и `audit`) с коротким путём к обёртке в нейтральном каталоге (скрипт, делающий `exec` интерпретатора проекта) и запускать субагента с cwd в пустом каталоге. Аудит сверяет начало команды с точной строкой промпта (интерпретатор, сокет, токен): `cd`, чужие интерпретаторы и сокеты, подстановки `$(...)`, `${...}` и обратные апострофы вне одинарных кавычек считаются нарушением.


## Простые методы и инфраструктура прогонов (этап 6а, 2026-12-21)

### Простые методы (`tasks/gsm/search`)

- Интерфейс: `run_method(chain, method, budget, *, model, seed, params, warm) -> MethodResult` (`best_cost`, `best_solution`, `history` лучшей стоимости по списанным оценкам, `evaluations`, `cache_hits`, `notes`). Методы: `single`, `block`, `random_block` (старый код `baselines.py` поверх бюджетируемого оценщика), `random_search`, `coordinate_descent`, `simulated_annealing`, `simple_rules`, `moncayo_polish`, `relaxation_round`. Список и привилегированные методы: `search/params.py` (`METHOD_NAMES`, `PRIVILEGED`, `STOCHASTIC`).
- Бюджет K = число вызовов `model.evaluate`, как у сервера (`evaluate` и `evaluate_patch`). Оценка общего старта списывает бюджет (у агента для сдачи старта тоже нужна оценка). Повтор уже оценённого решения бюджет не списывает (`cache_hits`; агент помнит свои вызовы), общий предохранитель числа предложений не даёт зациклиться. Итог метода: лучшее допустимое решение среди оценённых; `None`, если допустимого нет.
- Отличие от прежней нотации: раньше (`local_search`) старт оценивался вне бюджета; в едином интерфейсе он внутри, поэтому у `single`, `block`, `random_block` поиск получает K−1 оценок.
- `repair(chain, solution, model)` (`search/structure.py`): округление и обрезка в границы; проход по топологическому порядку: SI не меньше максимума S предшественников, S в диапазоне [lo, hi] (hi учитывает границы, SI + T и клиентский предел у стока; lo в moncayo следует из скрытой границы); если у какой-то стадии lo > hi, у неё и её предков S берётся минимальным и проход повторяется. Результат допустим в оценщике (property-тест на случайных входах), допустимое решение не меняется.
- Параметры: по dataclass на метод в `search/params.py` с `version` (сейчас `1`); значения по умолчанию, настроенные значения в `selected.json` прогона настройки. Результат метода хранит `params` и `version`.
- `relaxation_round`: переменные S (все стадии) и SI (стадии с предшественниками), цель `Σ coef·sqrt(tau + δ)` (δ = 0,001), линейные ограничения: границы, дуги `S_i <= SI_j`, `tau >= 0`, скрытая граница (moncayo), клиентский предел. Цель вогнутая: локальные решения в вершинах; поэтому несколько стартов (общий старт и вершины ЛП со случайной целью). Решатели: `slsqp` (масштабирование цели обязательно: без него SLSQP останавливается на старте), `trust-constr`, `slp` (последовательность ЛП через `scipy.optimize.linprog`, HiGHS); `auto`: slsqp при числе переменных до 100, иначе slp (SLSQP плотный: 227 переменных около 7 с и хуже по качеству, trust-constr быстрее, но уступает по качеству). Решение округляется (`nearest`, `tau_down`), чинится `repair` и оценивается; итерации решателя бюджет не списывают («белый ящик» вне бюджета, как у точного солвера); время решателя в `notes.whitebox_seconds`. Отступление от задания: для крупных цепей вместо SLSQP/trust-constr работает последовательность ЛП (`scipy.optimize`), иначе недостижимо по времени.
- `moncayo_polish`: покоординатный спуск из решения уровня Moncayo; получает информацию, недоступную агенту, поэтому в выбор метода для H3 не входит.

### Настройка (`baselines_tune`)

Сетки `GRIDS` (31 конфигурация), tune → выбор по (метод, K) → validation (другие seed-ы) → «лучший простой метод» по показателю (A1+A2)/2 (доли успехов H1 и H2 по кластерам; предрегистрация, H3), при равенстве меньший разрыв в moncayo; без привилегированных методов. Выход `derived/experiments/gsm/baselines_tune/<дата>/`: `results.csv` (строка = запуск), `summary.csv`, `selected.json` (`tuned_params`, `best_simple_method`, сетки, seed-ы), `report.md`. Каталог не перезаписывается. Test не читается.

### Прогоны агентов (`tasks/gsm/runs`)

- **План** (`runs/plan.py`, образец `experiments/gsm/plan_tune_example.yaml`): пункты `part`, `units` (`all`/`originals`/`copies`/список), `clusters`, `variants`, `agent_models`, `repeats`, `budget_k`, `eval_models` (`auto`: moncayo, у `h2_selected` ещё corrected), `baselines` (`methods`, `seeds`). Прогон либо целиком открытый, либо целиком test; для test явные id копий в плане запрещены.
- **Варианты** (`runs/variants.py`): V1 одна попытка (MCP graph, бюджет evaluate 1, без обратной связи), V2 graph без обратной связи с бюджетом K, V3 graph с обратной связью (основной), V4 flat с обратной связью. Отличие V1 от плана («один запрос без инструментов»): у крупных цепей данные не помещаются в промпт.
- **prepare**: `python -m dtllm.tasks.gsm.runs.prepare ПЛАН --run-id ID [--socket PATH]`: поднимает демон (отдельный процесс, переживает prepare; журнал `daemon.log`), регистрирует по эпизоду на «единица × модель оценки × вариант × модель агента × повтор» (журнал сервера `logs/epNNNN.jsonl`, драйвера `epNNNN.driver.jsonl`), пишет `plan.yaml` и манифест `episodes.json` (поля: `episode`, `token`, `item`, `variant`, `agent_model`, `repeat`, `k`, `budget`, `tools`, `feedback`, `attempt`; у открытых частей ещё `unit`, `cluster`, `part`, `kind`, `eval_model`, `canon`, `log`, `driver_log`) и в шапке `plan_sha256`, `prompt_sha256`, `socket`, `git_commit`. Для test в `derived/` попадают только токены, варианты, модели агентов, повторы, бюджет и непрозрачные id элементов (`it-` + хэш с солью прогона), модель оценки и единица там не указаны; полный манифест, журналы, записи и сводки в `<closed>/runs/<run_id>/` (права 0700 и 0600). Существующий каталог прогона не перезаписывается.
- **prompt**: `render_agent_prompt(token, variant, budget, python_cmd, socket, call_prefix)` по шаблону `prompts/agent_shell_v2.txt` (по умолчанию с этапа 6б; sha256 `f30d2f2ef17a3e6faae1e94b9754bd494006ce96bc870e548f60da909ec88a1f`, около 2500 знаков, лимит 4000; в шаблоне нет цифр, имён цепей и стадий, путей и тактических подсказок). Отличия от v1 (`agent_shell_v1.txt`, sha256 `d490a7931be21f875a47a0893b5cfa51f5b7e7cc99ea5f27b92d99de5226289d`, использовался в пилоте): бюджет оценок назван главным ресурсом (после первого допустимого решения продолжать искать улучшения через `evaluate`/`evaluate_patch`, пока бюджет не исчерпан или улучшить нельзя; сдавать лучшее); только инструмент выполнения команд и только команда драйвера, никаких других инструментов (поиск, чтение файлов, MCP среды); каждый вызов отдельная простая команда ровно в выданной форме (без циклов, переменных, `cd`, `;`, `&&`, проверок окружения). Печать: `python -m dtllm.tasks.gsm.runs.prompt --run-id ID --token TOKEN [--python PATH | --call-prefix КОМАНДА]`. Нестандартный сокет передаётся префиксом `DTLLM_EPISODES_SOCKET=...` в команде; `--call-prefix` подставляет готовую команду без токена (нейтральная обёртка) вместо интерпретатора и сокета.
- **collect**: `python -m dtllm.tasks.gsm.runs.collect --run-id ID`. По журналу сервера: решение = сданное (`episode_end.submitted`), иначе лучшее по нашему оценщику среди допустимых оценённых (правило предрегистрации); стоимость пересчитывается нашим оценщиком в модели эпизода (расхождение с внутренней стоимостью сервера считается в `score_mismatch`); `finished` = был `submit`; `parse_errors` = число вызовов с ошибкой, кроме «бюджет исчерпан» (неверный JSON в самой команде `call` в журнал сервера не попадает: его видит аудит). Запись = `RunRecord` + служебные поля (`valid`, `evaluations_used`, `s_gap`, `s_h1_success` и др.), метка метода `agent_<вариант>_<модель агента>`; `records.jsonl`, `summary.json`, `summary.md`. У записи поле `audit_category`: `data_access` (`valid: false`, эпизод остаётся в файле, исключается из `run_records(rows)` и основной сводки, его нужно перезапустить, после трёх неудач неуспех), `form` (действителен, считается: столбец «форма» и итог в `summary.md`/`summary.json`), `ok`, `unaudited` (аудита или транскрипта нет, эпизод считается действительным).
- **audit** (правило v2, этап 6б): `python -m dtllm.tasks.gsm.runs.audit --transcripts DIR --run-id ID [--call-prefix ПРЕФИКС] [--python PATH] [--out ИМЯ]`. Рекурсивно читает `agent-*.jsonl`, эпизод определяет по токену в первом сообщении пользователя. Строго допустима одна простая команда `Bash` `[DTLLM_EPISODES_SOCKET=ПУТЬ] python -m dtllm.core.episodes.call СВОЙ_ТОКЕН ИНСТРУМЕНТ [JSON]` либо, с `--call-prefix` (точный префикс команды агента без токена, например `/private/tmp/dtllm-agent/ep`), `ПРЕФИКС СВОЙ_ТОКЕН ИНСТРУМЕНТ ['JSON']`. Остальное делится на две категории (поле `audit_category` у нарушения, эпизода и записи `records.jsonl`). **«Доступ к данным»** (`data_access`, эпизод недействителен, `invalid_tokens`): чтение файлов и каталогов (`cat`, `ls`, `grep`, `find`, `head`, `open`), `ps`, `ctl`, python с иными модулями или кодом, пути репозитория, `derived/`, `data/`, закрытая папка, сокет напрямую, чужой токен, конвейеры, подстановки, перенаправления не в `/dev/null`, инструменты `Read`, `Grep`, `Glob`, `WebFetch`, `WebSearch`, `Edit`, `Write`, запуск субагентов, MCP-инструменты с непустым ответом (или без записанного ответа). **«Форма»** (`form`, эпизод действителен, `form_tokens`, считается и выводится в сводке): составные команды, где исполняются только вызовы драйвера со своим токеном (`for`, переменные, `cd` в `/tmp`, `/private/tmp` или каталог обёртки, несколько вызовов через `;` и `&&`, вызов обёртки по относительному пути после `cd` в её каталог), пустые операции (`echo`, `:`, `true`, `python -c "print(константа)"`), вызовы `TodoWrite`, `ToolSearch` и MCP-инструментов с пустым или отказным ответом (`is_error`, пусто, короткий текст с маркером отказа). Реализация: минимальный разбор shell (`_lex`, `_parse_list`, интерпретация с раскрытием переменных и циклов; подстановки `$(…)`, обратные апострофы, глобы, конвейеры, `<`, `&`, `{}` и всё неопознанное вызывают «доступ к данным»: при сомнении консервативно). Конечный `SubagentHandback` не нарушение. Результат `audit.json` (или `--out`, например `audit_v2.json` для переоценки без перезаписи) в открытой папке прогона: `invalid_tokens`, `form_tokens`, `counts`, транскрипты с `audit_category` (токены без единиц).
- **baselines**: `python -m dtllm.tasks.gsm.runs.baselines ПЛАН --run-id ID [--tune-dir ДАТА] [--workers N]`: те же единицы, модели оценки и K, повторы = seed-ы (детерминированные методы один раз); параметры из `--tune-dir/selected.json` для K пункта плана; **если для K или для метода настроек нет, явная `PlanError`** (с этапа 6б параметры другого K молча не подставляются; без `--tune-dir` значения по умолчанию); записи в `baseline_records.jsonl` (формат как у агентов, метка = имя метода). Настройка для K = 30: `baselines_tune --ks 30 --date 2026-12-21_k30`.
- Единицы и эталоны (`runs/units.py`): `list_units(part, layout, kind, clusters)`, `unit_reference(unit, layout)` (`ref_moncayo`, `level_corrected`, `best_corrected`, `h2_selected`, решение уровня Moncayo); для test копии и эталоны только из закрытой папки (`Layout.closed`).
- Тесты: `tests/tasks/gsm/test_search.py` (методы, ремонт), `test_baselines_tune.py`, `test_runs.py` (план, промпт, аудит на синтетических транскриптах, сквозной эпизод tune через демон и `call`, изоляция test на временной закрытой папке: в `derived/` нет ни пути канона, ни закрытой папки, ни id копии, ни чисел эталона); с этапа 6б ещё аудит v2 (формы и данные, реальные шаблоны пилота, инструменты, CLI с `--call-prefix` и `--out`), промпт v2, `audit_category` в `collect`, ошибка `tuned_params` для K без настроек).

### Доработка каркаса после пилота (этап 6б, 2026-12-21)

Пилот на tune (`derived/experiments/gsm/pilot_tune_2026-12-21/report.md`) показал: агенты тратят медиану 1 `evaluate` из 30; 12 из 35 эпизодов недействительны по строгому аудиту v1, почти все из-за формы команды. Изменено до заморозки: (1) промпт `agent_shell_v2` (бюджет как главный ресурс, только shell и только команда драйвера, каждый вызов простая команда); (2) аудит v2 с двумя категориями («доступ к данным» недействителен, «форма» действителен и считается), `--call-prefix`, `--out`; (3) настройка простых методов для K = 30 и жёсткая ошибка `runs.baselines` при отсутствии настроек для K плана; (4) `collect` пишет `audit_category`. Переоценка пилота по правилу v2 лежит рядом с `audit.json` в `audit_v2.json` (исходный `audit.json` не тронут). `core/` не менялся и по-прежнему без предметных терминов.

Оговорка: агенты Claude Code запускаются как встроенный тип субагента без проектного `CLAUDE.md`, но со своим системным промптом и набором инструментов среды; это ограничивает сравнимость с прямым вызовом модели и записано в предрегистрации (раздел 3, правило 8).

### Заморозка каркаса и итоговый анализ (этап 6в, 2026-12-21)

- Каркас **A-v1** заморожен (`docs/preregistration_A.md`): промпт `agent_shell_v2`, K = 30, субагенты Claude Code встроенного типа Explore (Haiku 5.5, Sonnet 5.5), план test `experiments/gsm/plan_test_A_v1.yaml`. `core/` не менялся и по-прежнему без предметных терминов.
- **`runs.prepare --dry-run`** (`plan_grid`, `render_grid`): раскладывает план на ячейки «пункт × вариант × модель агента × модель оценки» и печатает числа эпизодов и единиц; проверяет наличие файлов канонов и для test, что каноны копий лежат в `layout.closed`; ничего не регистрирует и не создаёт (ни демона, ни каталогов), id копий, пути и значения эталонов не возвращает (тест изоляции в `test_runs.py`). Для test эталоны всё же читаются (нужно число `h2_selected`), но только из закрытой папки и только в память процесса.
- **`tasks/gsm/runs/episode_stats.py`**: `build_stats(run_id, transcripts)` строит `episode_stats.json` (токены, ходы, вызовы, длительность по транскрипту субагента; платные и бесплатные вызовы по журналу сервера; сопоставление по `own_token` из `audit.json`) в каталоге данных прогона (для test закрытая папка).
- **Эталоны test-оригиналов** лежат в открытом `derived/reference/A` (читает `unit_reference`), эталоны и каноны test-копий только в закрытой папке; для оригиналов изоляция от агента процедурная (аудит транскриптов), см. `docs/preregistration_A.md`, раздел 9.
- **`tasks/gsm/analysis_report.py`**: `analyze_run(agent_rows, baseline_rows, infos, ...)` (чистая функция, тесты на синтетике) и `analyze_dir(run_id)` (читает `records.jsonl`, `baseline_records.jsonl`, необязательный `episode_stats.json` из каталога данных прогона, строит `UnitInfo` по эталонам: кластер, оригинал или копия, число стадий, статусы точных эталонов в обеих моделях, решение уровня Moncayo). Результат: `analysis.json`, `analysis.md`. Разделы: H1, H2, H3 (кластерно, знаково-перестановочный критерий и бутстреп из `analysis.py`; Холм по трём гипотезам каждой основной модели агента `agent_V3_*` и по всем сразу), анализ чувствительности (только единицы с эталоном `OPTIMAL` в соответствующей модели), простые методы и разности с агентом (описательно), H4 (V1, V2, V4 против V3 на оригиналах), H5 (Haiku 5.5 против Sonnet 5.5 и три группы по размеру цепи), «на память» (оригиналы против копий, контроль: компаратор H3), L1 (допустимость, разрыв, разрыв со штрафом 100% за недопустимый итог), L2 (доля совпавших значений S и SI с решением уровня Moncayo, диагностика; нужны поля `solution`, которые `collect` и `baselines` пишут с этапа 6в), L3 (ошибки разбора, эпизоды без `submit`, форма), L4 (evaluate, вызовы, время, токены из `episode_stats.json`).
- Для test результаты пишутся в `<closed>/runs/<run_id>/analysis.{md,json}` (права 0600), в stdout числа не печатаются; `--publish` копирует файлы в `derived/experiments/gsm/<run_id>/` (открытие test, после аудита). Недействительные по аудиту эпизоды исключаются; `--invalid-as-failure` засчитывает их неуспехом (правило после трёх попыток).
- `analysis.py` получил публичные имена `one_sample_test` и `paired_test`. Формат записей `collect` и `baselines` дополнен полем `solution` (словарь `S`, `SI` итогового решения; у записей пилотов его нет, тогда L2 в отчёте «—»).

### Каркас A-v2 (черновик, 2026-12-21)

Решение: `docs/harness_A_v2.md`. A-v1 заморожен; всё новое включается явно, умолчания воспроизводят A-v1.

- **Шаблоны промпта** (`runs/prompt.py`): реестр `TEMPLATES` (`agent_shell_v1`, `agent_shell_v2`, `agent_shell_v3`), `template_path/name/text/sha256` принимают имя или путь; `render_agent_prompt(..., template=...)`. Шаблон v3 использует плейсхолдер `{search_line}`, который `search_line(variant)` строит по варианту (у V1 нет призыва продолжать поиск, у вариантов с обратной связью оценки названы источником истины, у крупных цепей предложены правки частями через `evaluate_patch`); v2 и v1 плейсхолдера не имеют, их рендер побайтно прежний (тест с sha256). CLI `runs.prompt --template`; без него шаблон берётся из манифеста, несовпадение с манифестом даёт ошибку.
- **План** (`runs/plan.py`): необязательные ключи верхнего уровня `template` и `audit_rule`; `Plan.template`, `Plan.audit_rule`. `prepare` пишет в манифест `prompt_template`, `prompt_sha256` (по выбранному шаблону), `audit_rule`; `--dry-run` печатает шаблон и правило.
- **Аудит** (`runs/audit.py`): `--rule v2|v3` (по умолчанию v2). `v3_form_violation(name, command, dumped, result, own_token, prefix, violations)` заменяет нарушения «доступ к данным» одним нарушением «форма» в четырёх случаях (`form_unexecuted`, `form_permission_denied`, `form_empty_response`, `form_token_typo`; условия в докстринге модуля); `levenshtein`, `is_empty_payload`. Чужой токен не смягчается. `audit(..., rule="v3")` отказывает для test с шаблоном `agent_shell_v2`. В отчёте поле `rule`. `collect --audit ИМЯ` читает выбранный отчёт.
- **Workflow-скрипт** (`runs/workflow_script.py`): `generate(run_id, out_dir, slices, call_prefix, python_cmd, template)` читает открытый манифест `episodes.json` (токен, вариант, модель агента, бюджет; приватный манифест test не нужен и не читается), строит шаблоны с `{TOKEN}` по (вариант, бюджет), проверяет для каждого эпизода равенство подстановки и `render_agent_prompt`, пишет `workflow_<run_id>_<срез>.js` (права 0600): `export const meta` литералом, данные `const D = {...}`, `parallel` по эпизодам, `agent(..., {model, agentType: 'Explore'})`; результат — число завершённых и токены упавших эпизодов. Каждый токен встречается в файле один раз.
- **Повторы**: `PlanItem.repeats` порождает отдельные эпизоды (`repeat` = 0..R−1); `analysis._unit_means` усредняет повторы внутри единицы, затем единицы внутри кластера; тест `tests/tasks/gsm/test_a_v2.py`.
- Тесты A-v2: `tests/tasks/gsm/test_a_v2.py` (рендер v2, лимиты v3, план, четыре случая аудита, отказ v3 для test A-v1, workflow-скрипт с `node --check`, повторы).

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

Производные (`dtllm.tasks.gsm.model.derived`, аргумент `aggregation`):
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
- Формат YAML: стадии и дуги — строки во flow-стиле, `source` — одна строка с `sheets`; запись собственным детерминированным писателем (`dtllm.tasks.gsm.canon.convert.dump_chain`), числа через `repr(float)`.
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

- Точный MILP `dtllm.tasks.gsm.exact.milp.solve(chain, model, time_limit, mip_rel_gap=1e-9, warm_start=None, max_vars=3_000_000)`: HiGHS 1.16.1 через `highspy` (один поток на задачу, `mip_feasibility_tolerance=1e-9`, `mip_abs_gap=1e-9`). Формулировка точная, без кусочно-линейного приближения: переменные `S_j`, `SI_j` (только у стадий с предшественниками) целые; one-hot бинарные `y[j,k]` по значениям `tau = T_j + k`, `k` целое, `tau >= 0`; стоимость `coef_j * sqrt(tau) * y`; связь `SI_j + T_j - S_j = sum tau*y`; дуги `S_i <= SI_j`; `S_j <= max_service_time_j` у стадий без преемников. Верхняя граница `tau`: у источников `T`, у остальных `max_time - T` (moncayo) или `max_time` (corrected). `coef` и `max_time` берутся из `compute_derived` с агрегацией модели.
- Модели различаются не только скрытой границей, но и коэффициентами (агрегация `moncayo` против `topological`). Поэтому стоимости двух моделей на цепях 19, 23, 24 и, возможно, других несравнимы напрямую, а «corrected <= moncayo по стоимости» выполняется не всегда (например, цепь 32: 307968 против 288120, обе модели не закрыты за лимит).
- Проверка: каждое найденное решение (включая лучшее при `TIME_LIMIT`) проходит `evaluate` в той же модели; `feasible=False` или расхождение стоимости более `1e-6` относительной вызывает `ExactError`. В результате `cost` это стоимость оценщика.
- Результат `ExactResult`: `status` (`OPTIMAL`, `TIME_LIMIT`, `INFEASIBLE`, `NOT_ATTEMPTED`), `cost`, `best_bound`, `gap = (cost - bound)/cost`, `S`, `SI`, `runtime`, `n_vars`, `highs_version`, `reason`, `warm_start_used`. `NOT_ATTEMPTED` возвращается без построения модели, если число переменных больше порога (в прогоне ни разу не сработало: максимум около 134 тыс. переменных).
- Warm start: решение Moncayo 35min (`setSolution`), включено по умолчанию в CLI (`--no-warm-start` отключает), на корректность не влияет (тест). Файл эталона содержит `warm_start_used`.
- CLI `dtllm.tasks.gsm.exact.run` пишет `derived/reference/A/exact/<model>/chain_NN.json` (поля `ExactResult` плюс `chain_id`, `n_stages`, `time_limit`, `snapshot_date`, `solver`). `dtllm.tasks.gsm.exact.summary` пишет `derived/reference/A/exact_summary.csv`. Признак «доказанно оптимально по H1» это `status_moncayo == OPTIMAL` и `|rel_gap_moncayo| <= 1e-6`; тривиальность это `OPTIMAL` и стоимость `S=SI=0` совпадает с оптимумом (допуск 1e-9).
- Лимиты в снимке: 600 с на задачу для всех цепей; цепи 16 и 19 в модели moncayo пересчитаны с лимитом 1500 с (при 600 с были `TIME_LIMIT`, на 1500 с `OPTIMAL`). Время решения зависит от машины (8 ядер, 4 задачи параллельно).

## Фактические отличия от спецификации (объединение пакетов, 2026-12-20)

- Пакет коллег `digital_twin_llm` удалён; `dtllm` получил структуру `core/` + `tasks/gsm/`. Модули `canon`, `model`, `reference`, `exact` перенесены в `tasks/gsm/` без изменения логики (канон `canon/A` не изменился, снимки Moncayo и точные эталоны на цепях 01 и 07 совпадают с `derived/reference/A/`). Пути данных A вынесены в `tasks/gsm/paths.py`, общие пути — в `core/paths.py`.
- Из прототипа коллег перенесены: бюджет (`core/budget.py`, поле `max_graph_reads` стало `max_reads`), цикл агента (промпт, инструменты и вид инструментов приходят от среды), `ScriptedStub`, адаптер OpenAI-совместимого API (логика без изменений; класс назван `OpenAICompatModel`, список инструментов передаётся в `respond`), среда и три локальных поиска (переписаны на `Chain` и `evaluate`, добавлен параметр `model`).
- Не перенесено: канон/оценщик/кандидаты коллег (`gsm.py`, `canon.py`, схемы `gsm-*.schema.json`), чтение Willems и независимый MILP (`willems.py`, `reference.py`) как дубли `canon.convert`, `model.evaluate`, `exact`; генератор возмущений `perturb_case` (работал на готовых коэффициентах; этап 4 делает возмущения в сырых параметрах канона); CLI `python -m digital_twin_llm`.
- Изменено правило бюджета: вызов `evaluate`-инструмента с неверными аргументами теперь списывает оценку (у коллег не списывал; правило плана этапа 5). Инструменты чтения списывают бюджет и при ошибке (например, неизвестная стадия).
- Ручные примеры коллег сохранены как тест-векторы в `tests/tasks/gsm/test_toy_vectors.py` (учебные цепи в формате канона `dtllm` собираются в `tests/tasks/gsm/toy.py`; коэффициент `c_i` у нас выводится из сырых параметров, они подобраны под прежние `c_i`). Стоимости `5` и `3·sqrt(5)`, ромб, клиентские пределы совпали. Расхождение семантики: у коллег граница `max_net_lead_time` задавалась явно и только у архивных цепей, у нас в модели `moncayo` скрытая граница `tau_j <= max_time_j - T_j` действует у всех стадий с предшественниками. Поэтому план «задержки» (`3·sqrt(5)`) допустим в `corrected` и нарушает ровно `hidden_bound` в `moncayo`.
- Решение агента при инструментах: `stages: {id: {si, s}}` (как у коллег); внутри переводится в формат оценщика `{"S", "SI"}`. Стоимость недопустимого решения агенту не отдаётся (оценщик её считает).
- Общий старт: нулевые сроки; в модели `moncayo` при нарушении скрытой границы детерминированный ремонт `S` по топологическому порядку. Проверено: допустим на всех 38 цепях в обеих моделях.

## Фактические отличия от спецификации (этап 4, 2026-12-20)

- **Схема канона.** `chain_id` копии имеет вид `cp` + 8 hex (нейтральный, без номера исходной цепи); в `source` добавлены необязательные `parent_chain` и `perturbation {version, seed_id}`. `source.file`, `sha256`, `sheets` копии унаследованы от родителя, поэтому **среда и MCP-сервер не должны отдавать агенту `source`** (сейчас `GsmEnvironment.brief()` его не отдаёт). Загрузка копий: `canon.load.load_chain_file(path)`; проверка чисел стадий и дуг по таблицам Willems для копий отключена. Писатель `dump_chain` умеет и копии.
- **Возмущения (`perturb/core.py`, `PERTURB_VERSION="1"`).** `stage_cost` у стадий с положительной стоимостью: логнормальный множитель σ=0,3, обрезка [0,5; 2], 4 знака; `std_dev_demand` у стадий без преемников и с положительным std: тот же закон; `max_service_time` у стадий без преемников: целый сдвиг из [-2, 2], не меньше 0; `stage_time` у положительных: множитель σ=0,15, обрезка [0,7; 1,4], округление до исходной точности (целые остаются целыми, иначе 0,1), `stage_time_std` масштабируется тем же отношением; id заменяются на `st0001`..., строки стадий и дуг перемешиваются. Из-за перемешивания строк в цепях с признаком `relDepth_order_artifact` (19, 23, 24) копия в режиме `moncayo` может иметь иные коэффициенты, чем оригинал (порядок строк влияет на агрегацию `main.py`); это принято, копия сравнивается со своим эталоном.
- **Seed-ы.** `derive_seed(base, j)` даёт seed попытки j; `seed_id` и `copy_id` — хэши seed. Публичный базовый seed ячейки: `sha256(f"{SPLIT_SEED}:{часть}:{цепь}:{k}")`; для test: `secrets.randbits(64)` (хранится в `closed_dir()/seeds.json`, права 600).
- **Фильтр копий (`perturb/filter.py`).** (а) решение копии после обратного переименования отличается от решения оригинала **и** решение оригинала в копии либо недопустимо, либо дороже лучшего решения копии больше чем на 1e-6 (иначе различие могло быть выбором между равными оптимумами); (б) тривиальное решение с ремонтом (`common_start` в moncayo) хуже лучшего найденного на 5% и более; (в) в moncayo есть допустимое решение. Старт MILP копии: лучшее из общего старта и решения оригинала (если допустимо в копии). Для control (13, 31; их оригиналы тривиально оптимальны) уровень `feasible_only`: обязательно только (в), (а) и (б) считаются и пишутся. Если за `max_attempts=6` фильтр не пройден, берётся первая попытка с допустимым решением, копия помечается `filter_level: relaxed`; число попыток пишется в журнал ячейки.
- **Разбиение (`split/assign.py`).** Публичный seed жеребьёвки `SPLIT_SEED=20261220`. 32 цепи вне 01–04, 13, 31 сортируются по страте (полоса размера × h2_selected; полосы ≤60, 61–200, 201–700, >700; внутри страты порядок случайный), делятся на 4 блока по 8, в каждом блоке случайно 1 tune, 2 validation, 5 test. Жеребьёвка принимается, если в test не меньше 8 цепей h2_selected, в validation не меньше 2, в test есть все полосы; иначе следующая (`draw`+1). h2_selected: `improvement_corrected > 0,5%` в `exact_summary.csv`.
- **Хранение.** Открытое: `experiments/gsm/split_A.yaml` (части, seed-ы tune/validation/control, sha256 манифеста), `derived/canon/A_perturbed/<copy_id>.yaml` и `slots/<часть>_<цепь>_<k>.json` (журнал попыток, обратное переименование), `derived/reference/A/exact_perturbed/<model>/<copy_id>.json`, `derived/reference/A/perturbed_summary.csv`. Закрытое (`closed_dir()`): `canon/`, `slots/`, `seeds.json`, `reference/<model>/`, `test_summary.csv`, `manifest.json` (sha256 всех канонов оригиналов и копий, параметры, версии кода и солвера). Манифест хэшируется целиком; хэш лежит в `split_A.yaml` и `docs/preregistration_A.md`.
- **Эталоны копий.** Точный MILP в обеих моделях, лимит 300 с, 1 поток на задачу, 6 задач параллельно. «Решение уровня Moncayo» копии = лучшее решение в moncayo; его стоимость в corrected считает оценщик (`level_cost_corrected`); `improvement_corrected = max(0, (level − best_corrected)/level)`; `h2_selected` при значении больше 0,5%.
- **Изоляция.** Тест `tests/tasks/gsm/test_split.py` разбирает исходники агентских модулей (`core` кроме `paths.py`, `environment`, `baselines`, `agent_cli`, `mcp_server`, `model`, `canon/load`): нельзя имена `closed_dir`, `split`, `perturb`, `analysis`, строки `DTLLM_CLOSED_DIR`, `digital_twin_closed`, `exact_perturbed`, `derived/reference`; а также проверяет, что импорт `environment` и `baselines` не загружает `split` и `perturb`.
- **Анализ (`analysis.py`).** Формат записи `RunRecord(cluster, unit, method, repeat, eval_model, cost, finished, parse_errors)`; эталон `UnitReference(unit, cluster, ref_moncayo, level_corrected, best_corrected, h2_selected)`. Критерий: односторонний знаково-перестановочный по кластерам (точный при ≤16 кластеров, иначе Монте-Карло), бутстреп-интервал по кластерам, поправка Холма. Функции называются `run_h1`, `run_h2`, `run_h3`, `analyze`.

## Фактические отличия от спецификации (этап 5, 2026-12-21)

- MCP-сервер цепей переопределяет `list_tools` и `call_tool` у `MCPServer` (пакет `mcp` 2.4.0; `FastMCP` переименован в `MCPServer`): декораторы `@tool` проверяют схему до обработчика, что не позволяет списывать бюджет за неверные аргументы. Схемы инструментов объявляются вручную (`tasks/gsm/mcp_server/tools.py`), проверка делается внутри эпизода. Вид инструмента клиент берёт из `_meta["dtllm/kind"]`.
- `core/harness.py` получил необязательный хук `env.finalize(arguments)` при `finish`; без него поведение прежнее (тесты прежних сред не менялись).
- `best_so_far` при `feedback off` возвращает последнее допустимое решение, а не лучшее (см. выше).
- `evaluate` тоже делает оценённое решение рабочим (в плане это сказано только про `evaluate_patch`): так `get_current` всегда показывает последнее оценённое.
- Нарушения возвращаются при `feedback on` и недопустимом решении; при `feedback off` только `feasible: false`.
- Для изоляции `core/episodes/daemon.py` разбирает команду без `shlex.split` (имя `split` запрещено тестом изоляции агентских модулей); используется `shlex.shlex(..., whitespace_split=True)`.
