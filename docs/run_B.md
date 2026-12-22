# Тест B: команды

Сначала [run_other_models.md](run_other_models.md): разделы 1-6 (правила, данные, переменные `DTLLM_CLOSED_DIR_B`, `LABEL`, `MODEL`, `PROVIDER`, `BASE_URL`, `KEY_ENV`). Команда `runs_api` требует ключа. Эпизодов на одну модель: 176.

```shell
PLAN=experiments/salbp/plan_test_B_$LABEL.yaml
sed "s/agent_models: \[haiku, sonnet\]/agent_models: [$LABEL]/" experiments/salbp/plan_test_B.yaml > $PLAN
ID=test_B_$LABEL
T="$DTLLM_CLOSED_DIR_B/runs/$ID/transcripts"
R="$DTLLM_CLOSED_DIR_B/runs/$ID"

.venv/bin/python -m dtllm.tasks.salbp.runs.prepare $PLAN --dry-run                  # 176 эпизодов
.venv/bin/python -m dtllm.tasks.salbp.runs.prepare $PLAN --run-id $ID --lazy
.venv/bin/python -m dtllm.runs_api --family salbp --run-id $ID --agent-model $LABEL --model $MODEL \
    --provider $PROVIDER --base-url $BASE_URL --key-env $KEY_ENV
```

Дождитесь конца `runs_api`. Затем проверка:

```shell
.venv/bin/python -m dtllm.tasks.salbp.runs.audit --transcripts "$T" --run-id $ID \
    --call-prefix /private/tmp/dtllm-agent/ep --rule v3
```

Следующий блок останавливает демон, после этого доиграть эпизоды нельзя. Выполняйте его только после проверок из [run_other_models.md](run_other_models.md), раздел 8 (повторный `--resume` пишет «эпизодов к запуску: 0», в аудите «эпизодов без транскрипта 0», флажки «доступ к данным» разобраны):

```shell
.venv/bin/python -m dtllm.core.episodes.ctl shutdown
.venv/bin/python -m dtllm.tasks.salbp.runs.collect --run-id $ID
.venv/bin/python -m dtllm.tasks.salbp.runs.episode_stats --transcripts "$T" --run-id $ID
.venv/bin/python -m dtllm.tasks.salbp.runs.baselines $PLAN --run-id $ID \
    --tune-dir derived/experiments/salbp/baselines_tune/2026-12-21_k30 --workers 2
.venv/bin/python -m dtllm.tasks.salbp.analysis_report --run-id $ID --p0-h1 0.7 --p0-h2 0.5 --invalid-as-failure
cp "$R/analysis.md" "$R/analysis_invalid_as_failure.md"
.venv/bin/python -m dtllm.tasks.salbp.analysis_report --run-id $ID --p0-h1 0.7 --p0-h2 0.5
```

Вернуть: `analysis.md`, `analysis_invalid_as_failure.md` из `$R`, `derived/experiments/salbp/$ID/summary_test.json`. Подробности протокола: `docs/preregistration_B.md`.
