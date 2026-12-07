# Клик по рекомендации на главной Авито

Прогноз P(click) для показа объявления, метрика — ROC-AUC по всем строкам.
Ход работы, выводы по этапам и мотивировки — в [REPORT.md](../REPORT.md), графики EDA —
в [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb).

## Результат

| Модель | val ROC-AUC |
|---|---|
| MVP: XGBoost без эмбеддингов | 0.6586 |
| MLP: XGBoost + DCN-v2 | 0.6612 |
| **Итоговая посылка:** XGBoost + TabM + DCN-v2, по 3 сида | **0.6616** |

Посылка — в [submission/](../submission/): `val_predictions.csv` и `sample_submission.csv` в формате задания
(`evaluate.py` на val даёт 0.6616), предсказания MLP — в `submission/mlp/`. Данные задания в репозиторий
не входят.

## Запуск

Нужна Linux-машина с CUDA: всё обучение — на GPU. `/path/to/dataset` — папка задания (parquet-файлы и
CSV-шаблоны). Из корня репозитория:

```bash
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt
```

Всё с нуля (таблицы → признаки → проверка на будущее → эксперименты → рефит → посылки → диагностика),
2–3 часа на одной GPU:

```bash
bash scripts/reproduce.sh /path/to/dataset
```

Один эксперимент:

```bash
.venv/bin/python -m ctr.data.prepare --data-dir /path/to/dataset
```

```bash
.venv/bin/python -m ctr.train --data-dir /path/to/dataset --exp g4_history
```

EDA-ноутбук берёт путь к данным из переменной `CTR_DATA_DIR`.

## Файлы

| Путь | Что внутри |
|---|---|
| `ctr/data/` | компактные таблицы: история хранится один раз на устройство |
| `ctr/features/` | блоки признаков, всё только из прошлого |
| `ctr/models/` | реестр моделей: логрег, XGBoost, CatBoost, LightGBM, нейросети |
| `ctr/experiments.py` | реестр экспериментов = гипотезы из отчёта |
| `ctr/train.py`, `finalize.py`, `submit.py` | отбор, рефит на train+val, посылка |
| `ctr/tune.py`, `explain.py`, `benchmark.py` | тюнинг, объяснения, латентность |
| `tests/` | проверка на заглядывание в будущее и CPU-тесты логики |
| `scripts/` | полный прогон, парные сравнения, сегменты, замер утечки |
| `results/` | метрики запусков, парные бутстрэп-сравнения, объяснения |
| `submission/` | посылка и предсказания MLP |

## Заметки

- Признаки из будущего («это объявление покажут снова через минуту») дали бы val 0.740 вместо 0.659 у той же
  модели — они намеренно не используются.
- Чистый прогон с нуля повторил XGBoost-MVP и DCN до 6-го знака, тюнингованный XGBoost — в пределах 0.0001
  ([лог](../results/curves/clean_rerun.txt)).
