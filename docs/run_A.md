# Тест A (запасы): команды

Сначала [run_other_models.md](run_other_models.md): разделы 1-6 (правила, данные, переменные `DT_CLOSED`, `LABEL`, `MODEL`, `PROVIDER`, `BASE_URL`, `KEY_ENV`). Команды `runs_api` требуют ключа.

Два теста, выбирает владелец:

- **A-v2** (`plan_test_A_v2.yaml`): 384 эпизода на модель. Заморожен 2026-12-21, тег `harness-A-v2` (`docs/preregistration_A_v2.md`; пометка «ЧЕРНОВИК» в шапке файла плана устарела).
- **A-v1** (`plan_test_A_v1.yaml`): 223 эпизода на модель (из них основной блок 130, остальное абляции).

## A-v2

Переменная `DTLLM_CLOSED_DIR` здесь разная: для `prepare` и `baselines` это `$DT_CLOSED/A`, для остальных шагов `$DT_CLOSED/A/v2`. Поэтому она задана прямо в строках.

```shell
PLAN=experiments/gsm/plan_test_A_v2_$LABEL.yaml
sed "s/agent_models: \[haiku, sonnet\]/agent_models: [$LABEL]/" experiments/gsm/plan_test_A_v2.yaml > $PLAN
ID=test_A_v2_$LABEL
T="$DT_CLOSED/A/v2/runs/$ID/transcripts"

DTLLM_CLOSED_DIR="$DT_CLOSED/A" .venv/bin/python -m dtllm.tasks.gsm.runs.prepare $PLAN --dry-run          # 384 эпизода
DTLLM_CLOSED_DIR="$DT_CLOSED/A" .venv/bin/python -m dtllm.tasks.gsm.runs.prepare $PLAN --run-id $ID --lazy
DTLLM_CLOSED_DIR="$DT_CLOSED/A/v2" .venv/bin/python -m dtllm.runs_api --family gsm --run-id $ID \
    --agent-model $LABEL --model $MODEL --provider $PROVIDER --base-url $BASE_URL --key-env $KEY_ENV
```

Дождитесь конца `runs_api`. Затем проверка:

```shell
DTLLM_CLOSED_DIR="$DT_CLOSED/A/v2" .venv/bin/python -m dtllm.tasks.gsm.runs.audit --transcripts "$T" --run-id $ID \
    --call-prefix /private/tmp/dtllm-agent/ep --rule v3
```

Следующий блок останавливает демон, после этого доиграть эпизоды нельзя. Выполняйте его только после проверок из [run_other_models.md](run_other_models.md), раздел 8 (повторный `--resume` пишет «эпизодов к запуску: 0», в аудите «эпизодов без транскрипта 0», флажки «доступ к данным» разобраны):

```shell
.venv/bin/python -m dtllm.core.episodes.ctl shutdown
DTLLM_CLOSED_DIR="$DT_CLOSED/A/v2" .venv/bin/python -m dtllm.tasks.gsm.runs.collect --run-id $ID
DTLLM_CLOSED_DIR="$DT_CLOSED/A/v2" .venv/bin/python -m dtllm.tasks.gsm.runs.episode_stats --transcripts "$T" --run-id $ID
DTLLM_CLOSED_DIR="$DT_CLOSED/A" .venv/bin/python -m dtllm.tasks.gsm.runs.baselines $PLAN --run-id $ID \
    --tune-dir derived/experiments/gsm/baselines_tune/2026-12-21_k30
export DTLLM_CLOSED_DIR="$DT_CLOSED/A/v2"
R="$DTLLM_CLOSED_DIR/runs/$ID"
.venv/bin/python -m dtllm.tasks.gsm.analysis_report --run-id $ID --p0-h1 0.25 --p0-h2 0.2 --invalid-as-failure
cp "$R/analysis.md" "$R/analysis_invalid_as_failure.md"
.venv/bin/python -m dtllm.tasks.gsm.analysis_report --run-id $ID --p0-h1 0.25 --p0-h2 0.2
export DTLLM_CLOSED_DIR="$DT_CLOSED/A"
```

## A-v1

```shell
PLAN=experiments/gsm/plan_test_A_v1_$LABEL.yaml
sed -e "s/agent_models: \[haiku, sonnet\]/agent_models: [$LABEL]/" -e "s/agent_models: \[sonnet\]/agent_models: [$LABEL]/" \
    experiments/gsm/plan_test_A_v1.yaml > $PLAN
ID=test_A_v1_$LABEL
export DTLLM_CLOSED_DIR="$DT_CLOSED/A"
T="$DTLLM_CLOSED_DIR/runs/$ID/transcripts"

.venv/bin/python -m dtllm.tasks.gsm.runs.prepare $PLAN --dry-run
.venv/bin/python -m dtllm.tasks.gsm.runs.prepare $PLAN --run-id $ID --lazy
.venv/bin/python -m dtllm.runs_api --family gsm --run-id $ID --agent-model $LABEL --model $MODEL \
    --provider $PROVIDER --base-url $BASE_URL --key-env $KEY_ENV
```

Дождитесь конца `runs_api`. Затем проверка:

```shell
.venv/bin/python -m dtllm.tasks.gsm.runs.audit --transcripts "$T" --run-id $ID --call-prefix /private/tmp/dtllm-agent/ep
```

Следующий блок останавливает демон, после этого доиграть эпизоды нельзя. Выполняйте его только после проверок из [run_other_models.md](run_other_models.md), раздел 8 (повторный `--resume` пишет «эпизодов к запуску: 0», в аудите «эпизодов без транскрипта 0», флажки «доступ к данным» разобраны):

```shell
.venv/bin/python -m dtllm.core.episodes.ctl shutdown
.venv/bin/python -m dtllm.tasks.gsm.runs.collect --run-id $ID
.venv/bin/python -m dtllm.tasks.gsm.runs.episode_stats --transcripts "$T" --run-id $ID
.venv/bin/python -m dtllm.tasks.gsm.runs.baselines $PLAN --run-id $ID --tune-dir derived/experiments/gsm/baselines_tune/2026-12-21_k30
R="$DTLLM_CLOSED_DIR/runs/$ID"
.venv/bin/python -m dtllm.tasks.gsm.analysis_report --run-id $ID --invalid-as-failure
cp "$R/analysis.md" "$R/analysis_invalid_as_failure.md"
.venv/bin/python -m dtllm.tasks.gsm.analysis_report --run-id $ID
```

У A-v1 аудит по правилу v2 (без `--rule`): так он был предрегистрирован. Часть анализа A-v1 сравнивает именно haiku и sonnet; при одной своей модели эти разделы будут неполными.

Вернуть: `analysis.md`, `analysis_invalid_as_failure.md` из `$R`, `derived/experiments/gsm/$ID/summary_test.json`.
