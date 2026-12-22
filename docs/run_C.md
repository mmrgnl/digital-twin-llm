# Тест C: команды

Сначала [run_other_models.md](run_other_models.md): разделы 1-6 (правила, данные, переменные `DTLLM_CLOSED_DIR_C`, `LABEL`, `MODEL`, `PROVIDER`, `BASE_URL`, `KEY_ENV`). Команда `runs_api` требует ключа. Эпизодов на одну модель: 80.

```shell
PLAN=experiments/ihtc/plan_test_C_$LABEL.yaml
sed "s/agent_models: \[haiku, sonnet\]/agent_models: [$LABEL]/" experiments/ihtc/plan_test_C.yaml > $PLAN
ID=test_C_$LABEL
T="$DTLLM_CLOSED_DIR_C/runs/$ID/transcripts"
R="$DTLLM_CLOSED_DIR_C/runs/$ID"

.venv/bin/python -m dtllm.tasks.ihtc.runs.prepare $PLAN --dry-run                  # 80 эпизодов
.venv/bin/python -m dtllm.tasks.ihtc.runs.prepare $PLAN --run-id $ID --lazy
.venv/bin/python -m dtllm.runs_api --family ihtc --run-id $ID --agent-model $LABEL --model $MODEL \
    --provider $PROVIDER --base-url $BASE_URL --key-env $KEY_ENV
```

Дождитесь конца `runs_api`. Затем проверка:

```shell
.venv/bin/python -m dtllm.tasks.ihtc.runs.audit --transcripts "$T" --run-id $ID \
    --call-prefix /private/tmp/dtllm-agent/epc --rule v3
```

Следующий блок останавливает демон, после этого доиграть эпизоды нельзя. Выполняйте его только после проверок из [run_other_models.md](run_other_models.md), раздел 8 (повторный `--resume` пишет «эпизодов к запуску: 0», в аудите «эпизодов без транскрипта 0», флажки «доступ к данным» разобраны):

```shell
.venv/bin/python -m dtllm.core.episodes.ctl shutdown
.venv/bin/python -m dtllm.tasks.ihtc.runs.collect --run-id $ID
.venv/bin/python -m dtllm.tasks.ihtc.runs.episode_stats --transcripts "$T" --run-id $ID
.venv/bin/python -m dtllm.tasks.ihtc.runs.baselines $PLAN --run-id $ID \
    --tune-dir derived/experiments/ihtc/baselines_tune/2026-12-22_k30 --workers 2
.venv/bin/python -m dtllm.tasks.ihtc.analysis_report --run-id $ID --p0-h1 0.5 --p0-h2 0.2 --invalid-as-failure
.venv/bin/python -m dtllm.tasks.ihtc.analysis_report --run-id $ID --p0-h1 0.5 --p0-h2 0.2
```

У наших моделей эпизод C занимал в среднем 3–4 минуты; другая модель может работать дольше. Если аудит пишет «эпизодов без транскрипта» больше нуля, до остановки демона повторите `runs_api` с `--resume` и аудит. Если после трёх попыток такие эпизоды остались, добавьте к `collect` флаг `--allow-missing-transcripts`. По предрегистрации C (раздел 4, правило 3) причину каждого эпизода без вызовов нужно посмотреть и записать в `audit_review.md` тоже до остановки демона.

Вернуть: `analysis.md`, `analysis_invalid_as_failure.md` из `$R`, `derived/experiments/ihtc/$ID/summary_test.json`. Подробности протокола: `docs/preregistration_C.md`, `docs/family_C_runs.md`.
