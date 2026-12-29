# Эксперименты семейства C (IHTC-2024)

- `split_C.yaml`: разбиение (tune, validation: seed, ячейка, sha256, hard; test: только число и sha256 манифеста). Описание: `docs/family_C_split.md`.

```
.venv/bin/python -m dtllm.tasks.ihtc.split build --parts tune validation    # возобновляемо, около 7 минут
.venv/bin/python -m dtllm.tasks.ihtc.split build --parts test               # один раз (после manifest.json отказывает)
.venv/bin/python -m dtllm.tasks.ihtc.split finalize                         # manifest.json, split_C.yaml
.venv/bin/python -m dtllm.tasks.ihtc.split verify --parallel 6              # повторная проверка, около 3 минут
.venv/bin/python -m dtllm.tasks.ihtc.baselines_tune --date ГГГГ-ММ-ДД       # настройка простых методов, K = 30, около 10 минут
```
