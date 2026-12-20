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
