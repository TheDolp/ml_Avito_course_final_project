# Что приложить автору

Обучать модели снова не нужно. Нужны артефакты **исходного** проекта `5a29cb0`,
который сформировал CSV в `submission/`. Исходные данные берутся из задания.

## Файлы

Для test используются девять папок `work/runs/train_val/`, для проверки на val
и повторных абляций — девять папок `work/runs/train/`:

```text
x_xgb          x_xgb_seed1          x_xgb_seed2
x_tabm         x_tabm_seed1         x_tabm_seed2
x_dcn          x_dcn_seed1          x_dcn_seed2
```

В каждой папке нужен исходный `result.json` и сохранённые прогнозы для проверки:
`val_pred.npy` в режиме train, `test_pred.npy` в режиме train_val. Для XGBoost
нужны `model.xgb.json` и `categories.npz`; для TabM/DCN — `model.pt`.
В финальный архив готовые прогнозы `.npy` не включаются: inference вычисляет их
заново по весам.

Также нужны существующие `work/cache/{impressions,items,history}.parquet` и
`work/features/{train,train_val}/`: `.parquet` и `.json` блоков `context`, `labels`,
`exposure`, `history`, `similarity`, `knn`, `past_sim`. Проще указать путь к своему
исходному `work`, ничего не перекладывая. Это сохраняет точные входы, на которых
работали веса, включая порядок категорий и признаки KNN.

## Одна команда подготовки

Из корня этой ветки, после установки зависимостей:

```bash
PYTHON_BIN=.venv/bin/python bash scripts/package_author.sh /path/to/data /path/to/original/work artifacts/original
```

Скрипт не вызывает обучение. Он:

1. Загружает реальные checkpoints и сравнивает каждый с его исходными прогнозами.
2. Сравнивает итоговый ансамбль с опубликованными CSV, сохраняя исходную калибровку.
3. Проверяет применение каждого комплекта в отдельном процессе.
4. Вычисляет модели/сиды/ансамбли без новых обучений, с 500 bootstrap-повторами.
5. Создаёт `final-test.tar.gz`, `final-val.tar.gz`, CSV, `model_ablations.json`,
   `SHA256.json` и, только при полном успехе, `READY.txt`.

При различии прогнозов **не менять допуск ради прохождения проверки**. Проверить
версию XGBoost, исходный feature cache, состав моделей, режим train/train_val и
файл калибровки. До получения этих файлов полный ансамбль локально не проверен.

Для применения только test-весов можно выполнить отдельно:

```bash
source scripts/final_members.sh
python -m ctr.package_original --data-dir /path/to/data --work-dir /path/to/original/work \
  --mode train_val --runs $MEMBERS --calibration submission/submission.json --out artifacts/final-test
python -m ctr.predict --bundle artifacts/final-test --out artifacts/test.csv \
  --reference submission/sample_submission.csv
```

## Если исходный кэш не сохранился

В этой ветке сохранён исходный feature pipeline. Его можно выполнить заново
без обучения моделей, в **отдельной новой рабочей папке**:

```bash
python -m ctr.data.prepare --data-dir /path/to/data --work-dir /path/to/rebuilt-work
python -m ctr.features.assemble --data-dir /path/to/data --work-dir /path/to/rebuilt-work \
  --mode train --blocks context labels exposure history similarity knn past_sim
python -m ctr.features.assemble --data-dir /path/to/data --work-dir /path/to/rebuilt-work \
  --mode train_val --blocks context labels exposure history similarity knn past_sim
```

Скопировать свои исходные `runs/` в эту новую папку и выполнить упаковку.
Использовать версии зависимостей исходного обучения. Воспроизведение кэша на
другом оборудовании может давать численные различия; гарантией служит проверка
прогнозов, а не само успешное выполнение подготовки. Если проверка не проходит,
нужен исходный кэш/окружение автора, а не автоматическое переобучение.

## Передача преподавателю

Архив содержит замороженные признаки и item embeddings официального набора.
Его нельзя публиковать в публичном GitHub по правилу задания о данных. Передать
через разрешённое для задания хранилище; в репозиторий добавить только ссылку,
SHA256, итог проверки и таблицу новых абляций. Загружать следует доверенные
checkpoints автора: формат PyTorch использует pickle.

- Ссылка на архив test: **заполняет автор после успешной упаковки**.
- SHA256: **из созданного SHA256.json**.
- Полная проверка авторских весов: **ожидается**.
- Презентация: экспортировать PPTX из ссылки в `presentation/README.md`,
  заполнить имена и вклад трёх участников.
