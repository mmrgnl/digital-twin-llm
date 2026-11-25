# Данные трёх семейств

Скачано 04.11.2026. Выбор семейств: `../optimal_reference_sets.md`.

## Перенос на другое устройство (25.11.2026)

Git переносит этот список, но не сами наборы данных: каталоги ниже исключены
из Git. Данные будут переданы отдельно; после получения сохранить их под
`data/` с прежними именами каталогов.

| Каталог | Что нужно передать | Приоритет |
|---|---|---|
| `A_willems38_moncayo/` | Архив и распакованный `moncayo_gsm_inventory/`: исходный Excel 38 цепей Willems, решения `sol_gurobi/`, начальные решения, скрипты и графики | Первый этап: проверка статусов решений и воспроизведение оптимумов |
| `B_salbp/` | `scholl_1993/`, `otto_2013/`, `zenodo_19738379/ML_datasets/`, включая описания форматов и исходные архивы, если они сохранены | Следующий этап после A |
| `C_ihtc2024/` | Экземпляры, решения `public/` и `hidden/`, CSV результатов, `IHTP_Validator.cc`, `toy.json` и `toy_solution.json` | Отдельное закрытое семейство; не использовать для настройки каркаса |

По имеющемуся описанию полный комплект занимает около 3,5 ГБ; основная часть —
SALBP ML dataset. Для ближайшего шага нужен прежде всего набор A. Источники,
состав и ранее проверенные контрольные суммы перечислены ниже. До получения
данных можно продолжать работу с документацией, но проверять оптимумы без
исходных экземпляров и решений нельзя. Автоматической загрузки в проекте пока нет.

## A. Willems-38 + Moncayo-Martínez — `A_willems38_moncayo/`

- `moncayo_gsm_inventory.zip` (8,4 МБ) из Zenodo 10.5281/zenodo.8209331, лицензия `other-open`. MD5 совпадает с Zenodo.
- Распаковано в `moncayo_gsm_inventory/` (538 файлов):
  - `supply_chains_data/MSOM-06-038-R2 Data Set in Excel.xls` — исходный набор Willems (38 цепей);
  - `sol_gurobi/gurobi_instance_01..38.csv` — решения Gurobi;
  - `init_sol_pyomo/`, `hint_start_*min/` — начальные решения и прогоны с подсказками;
  - `Graphs/` — графики структуры цепей; скрипты R и Python.

## B. SALBP — `B_salbp/`

- `scholl_1993/` — классические экземпляры Scholl с assembly-line-balancing.de: `SALBP-data-sets.zip` (27 файлов), описание набора и формата (PDF).
- `otto_2013/` — набор Otto и др. (2013): `SALBP_benchmark.zip`, внутри xlsx с деталями и zip по размерам n=20, 50, 50 permuted, 100, 1000. Вложенные zip не распакованы.
- `zenodo_19738379/ML_datasets/` (3,4 ГБ, 88 файлов) — SALBP-1 ML dataset, CC BY 4.0. Архив `ML_datasets.zip` (609 МБ, MD5 c61adad8f849745b5391090a5f513711 совпал с Zenodo) распакован и удалён; `.DS_Store` и `.ipynb_checkpoints` не распаковывались.
  - `ALBP_instances/` (39 файлов, 1,0 ГБ);
  - `Edge data/` (16 файлов, 2,3 ГБ) — пересчёт после удаления рёбер графа;
  - `Graph data/` (30 файлов, 121 МБ);
  - `data_load_example.ipynb` — пример загрузки.

## C. IHTC-2024 — `C_ihtc2024/`

Источник: ihtc2024.github.io/assets/files/.

- `ihtc2024_test_dataset.zip` (10 экз.) + `ihtc2024_test_solutions.zip` (20 файлов);
- `ihtc2024_competition_instances.zip` (30 экз., i01..i30);
- `ihtc2024_final_instances.zip` (60 файлов);
- `solutions/public/sol_i01..30.json`, `solutions/hidden/sol_m01..30.json` — решения с сайта;
- `ihtc2024_fin_results.csv`, `ihtc2024_ph1_results.csv`, `ihtc2024_ph1_inst_rank.csv` — результаты соревнования;
- `IHTP_Validator.cc` — официальный валидатор; `toy.json`, `toy_solution.json` — пример.

Лицензия IHTC на сайте не указана.
