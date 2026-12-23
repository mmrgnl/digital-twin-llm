# Курсовой проект GNN (ИТМО): что добавляет граф к прогнозу стоимости цепи поставок

Ветка: `feat/gnn-course`. Проект самостоятельный (не часть диплома): в работу
включены кандидаты для всех 38 сетей Willems, дипломный каркас и его выборки не
затрагиваются. После фильтра `corrected-OPTIMAL` осталось 165 экземпляров от 34
топологий; четыре исходные сети с `TIME_LIMIT` в обучение и оценку не входят.

**Комплект для защиты:** [единый выполненный ноутбук](final_project_submission.ipynb),
[единая презентация](presentation/slides_submission.md),
[краткая шпаргалка](presentation/defense_cheat_sheet.md) и
[полный сценарий с Q&A](presentation/defense_guide.md).
**Справка:** [теория, датасет, решение, необходимые данные и повторный запуск](project_reference.md).
**Архив:** [ноутбук этапа 1](final_project.ipynb) и
[ноутбук этапа 2](final_project_track2.ipynb) сохраняют первоначальные эксперименты;
их ранние формулировки не заменяют итоговый комплект.

## Постановка

Один граф цепи поставок -> прогноз одного числа: оптимальной стоимости в модели
GSM `corrected` (HiGHS 1.16.1, только статус `OPTIMAL`).

- Baseline без графа: LightGBM (согласованная пара), а также константа, Ridge,
  ExtraTrees; лучший табличный = Tabular-best.
- Графовая модель: GIN с направленными рёбрами.
- H1: рёбра помогают — GIN против заново обученной GIN без рёбер.
- H2: выигрыш от рёбер растёт с разветвлённостью сети (доля стадий с out-degree > 1).
- Метрика: макро-MAE (среднее по родительским сетям), дополнительно pooled MAE, MAPE.
- Seed-ы: 0–4. Split групповой по родительской сети, seed 42, фиксируется в манифесте.

Согласование темы: `docs/gnn-course/advisor-correspondence.md`.
Протокол: `C:\Users\Alexander\.opencode\plan\gnn-course-final-plan-2026-12-22.md` (v2.0).

## Структура

```
course/gnn/
  README.md                  этот файл
  project_reference.md       справка: теория, данные, решение, повторный запуск
  requirements-freeze.txt    версии ML-зависимостей (ставятся в .venv репозитория)
  code/                      скрипты проекта (очереди решения, датасет, модели)
  results/                   метрики, таблицы, конфиги прогонов (мелкое, в git)
  final_project_submission.ipynb  итоговый блокнот
  final_project*.ipynb       блокноты отдельных этапов
  presentation/              презентации и шпаргалки
  data/                      НЕ в git: пакет коллеги, решения, индекс датасета
```

## Данные (вне git)

- `data/package/` — пакет коллеги `gsm_course_2026-12-22` (SHA-256
  `caa51fa9215868621e13a4b6fe8a3be4167dbd0a5d87b869f6e91bd3f8f28e03`): 18 канонов,
  34 копии, решения `corrected`/`moncayo`, словарь полей, структурные таблицы.
- `data/reference_originals/` — наши решения 38 оригиналов (HiGHS, corrected;
  номинально 3600 с, исторический `chain_01` — 600 с; исключения фиксируются в манифесте).
- `data/reference_copies/` — наши решения 34 копий из пакета (3600 с).
- `data/extra_copies/` — новые копии (если будет очередь 3).
- `data/processed/` — `dataset_index.csv`, манифест, признаки.

Метки: только `corrected` + `OPTIMAL`. Каноны оригиналов — `canon/A/` репозитория.

Для повторного выполнения **только итогового ноутбука** полный пакет не нужен: достаточно
`dataset_index.csv`, `features_tabular.csv` и трёх OOF-файлов (`extratrees_full`, `gin`,
`gin_no_edge`) в `data/processed/`. Точные пути, назначение файлов, установка и команда
Run All приведены в [справке для участников](project_reference.md#5-как-коллегам-повторить-выполненный-ноутбук).

## Окружение

Используется `.venv` корня репозитория (Python 3.12.10, highspy 1.16.1).
ML-зависимости поставлены императивно (`uv pip install`), pyproject/uv.lock
диплома не менялись; версии зафиксированы в `requirements-freeze.txt`.

```
uv pip install -e .
uv pip install -r course/gnn/requirements-freeze.txt
.venv\Scripts\python.exe -m course.gnn.code.<модуль> ...
```

Freeze-файл не содержит editable-путь к чужому локальному каталогу: корневой пакет
`dtllm` устанавливается отдельной командой из корня репозитория.

## Воспроизведение

Оригиналы — [Willems-38, Zenodo 8209331](https://doi.org/10.5281/zenodo.8209331),
каноны уже находятся в `canon/A/`. Для точного воспроизведения нужны локальный пакет
копий и снимок `course/gnn/data/` с принятыми решениями и производными файлами.
Из публичных оригиналов без пакета коллеги тот же набор из 165 экземпляров не собрать.

Итоговый ноутбук запускается из проектной `.venv` и использует сохранённые отчёты,
`data/processed/dataset_index.csv`, `features_tabular.csv` и три `oof_*.csv`.
Для подготовки данных с нуля в отдельной копии репозитория после восстановления пакета:

```powershell
.venv\Scripts\python.exe -m course.gnn.code.solve_queue --queue originals --time-limit 3600 --workers 4
.venv\Scripts\python.exe -m course.gnn.code.solve_queue --queue copies --time-limit 3600 --workers 4
.venv\Scripts\python.exe -m course.gnn.code.queue3_copies
.venv\Scripts\python.exe -m course.gnn.code.build_dataset
.venv\Scripts\python.exe -m course.gnn.code.build_features
.venv\Scripts\python.exe -m course.gnn.code.train_tabular
.venv\Scripts\python.exe -m course.gnn.code.train_gin
.venv\Scripts\python.exe -m course.gnn.code.evaluate_test
.venv\Scripts\python.exe -m course.gnn.code.analyze
.venv\Scripts\python.exe -m course.gnn.code.track2 development
.venv\Scripts\python.exe -m course.gnn.code.track2_ablation
.venv\Scripts\python.exe -m course.gnn.code.track2 test2
.venv\Scripts\python.exe -m course.gnn.code.track3
.venv\Scripts\python.exe -m course.gnn.code.track2_seed_report
```

Это полная последовательность **исходного протокола для отдельной чистой копии**, а не
команды исправления отчётности. В текущей копии `evaluate_test`, `analyze` и `track2
test2` не запускались повторно: они относятся к уже проведённым оценкам test. Новый
`track2_seed_report` лишь читает сохранённые прогнозы и пишет отдельную сводку seed-ов.

Для воспроизведения диагностики этапа 3 по исходному снимку данных и исходным
`split.json`, `frozen_configs.json`, `selection_decision.json`:

```powershell
.venv\Scripts\python.exe -m course.gnn.code.track3
```

Этап 3 записывает [отчёт development](results/track3/development.json).
Новый запуск очередей солвера может изменить временные метки и хэш индекса;
этап 3 сверяет хэши с исходным решением об отборе. Ранее проведённые оценки test
в итоговом блокноте читаются из отчётов. Команды для этапа 2 перечислены
в [его инструкции](results/track2/README.md).

## Что остаётся перед фактической отправкой

- Состав из четырёх участников **уже согласован** с преподавателем 16.12.2026
  (`docs/gnn-course/advisor-correspondence.md`). У всех участников общая группа
  **S4101**, она указана в итоговых материалах. Официальное задание просит указать
  вклад каждого: общую формулировку нужно заменить фактическим вкладом участников
  либо явно согласовать такой вариант.
- Выполненный ноутбук воспроизводит отчёт из локального снимка данных, а не повторяет
  обучение. Для буквального выполнения критерия «от загрузки данных до итоговых
  результатов» нужен отдельный чистый сквозной прогон и передача разрешённого снимка
  данных либо явное согласование report-only формата.
- [Поправки после read-only review](results/reporting_corrections_2026-12-23.md)
  не заменяют исходные экспериментальные JSON и не содержат новых оценок test.
