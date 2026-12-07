# Клик по рекомендации на главной Авито

> **Ветка исправлений после аудита.** Состав моделей сохранён. Исторический AUC
> 0.6616 и CSV ниже относятся к исходному commit `5a29cb0`. После исправления KNN
> полный ансамбль ещё не переобучен: готовых исправленных весов пока нет.

- [Задача, архитектура и время обучения](docs/PROJECT_OVERVIEW.md).
- [Что исправлено и что осталось](docs/CHANGES.md).
- [Комплект сдачи](docs/SUBMISSION_CHECKLIST.md): код/EDA, обученные веса с inference,
  test CSV и презентация; GUI не требуется.
- [Применение готовых весов](docs/INFERENCE.md): `python -m ctr.predict --bundle ... --out ...`.
- [Презентация, 10 слайдов](presentation/README.md), имена/вклады пока шаблоном.
- [Все локальные измерения и отрицательные результаты](results/audit/README.md),
  включая стекинг/блендинг и ограничения сравнения без исходных весов.


Прогноз P(click) для показа объявления, метрика — ROC-AUC по всем строкам.
Ход работы, выводы по этапам и мотивировки — в [REPORT.md](REPORT.md), графики EDA —
в [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

## Исторический результат

| Модель | val ROC-AUC |
|---|---|
| MVP: XGBoost без эмбеддингов | 0.6586 |
| Малый ансамбль: XGBoost + DCN-v2 | 0.6612 |
| **Итоговая посылка:** XGBoost + TabM + DCN-v2, по 3 сида | **0.6616** |

Посылка — в [submission/](submission/): `val_predictions.csv` и `sample_submission.csv` в формате задания
(`evaluate.py` на val даёт 0.6616), предсказания MLP — в `submission/mlp/`. Данные задания в репозиторий
не входят.

## Запуск

Полный исходный рецепт рассчитан на Linux с CUDA. Инференс и регрессионные тесты поддерживают CPU. `/path/to/dataset` — папка задания (parquet-файлы и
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
- Согласно сохранённому логу исходной версии, чистый прогон с нуля повторил XGBoost-MVP и DCN до 6-го знака, тюнингованный XGBoost — в пределах 0.0001
  ([лог](results/curves/clean_rerun.txt)).

## Проверки и точные параметры

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest tests/test_units.py tests/test_audit_fixes.py -q
```

Optuna сохраняет study в `work/runs/tune/studies.sqlite3`, все trials в CSV,
параметры лучшего trial — без округления в JSON. Новые trials не подменяют
финальный рецепт автоматически. Для отдельного проверяемого запуска:

```bash
.venv/bin/python -m ctr.tune --data-dir /path/to/dataset --exp r_pastsim_xgb --trials 40
.venv/bin/python -m ctr.train --data-dir /path/to/dataset --exp r_pastsim_xgb \
  --params-json work/runs/tune/r_pastsim_xgb_xgb.json
```

Это новая исследовательская итерация; её результат нельзя приписывать прежнему
ансамблю. `ctr.finalize` использует точный конфиг соответствующего train-запуска.
