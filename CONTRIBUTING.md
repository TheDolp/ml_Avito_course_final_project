# Как предложить изменения

Репозиторий публичный. Любой может сделать fork, создать ветку и открыть pull request.
Прямой push доступен владельцу и участникам, которых владелец добавил в
Settings → Collaborators. Публичность сама по себе не даёт всем право записи.

Перед pull request:

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest tests/test_units.py tests/test_original_delivery.py -q
```

В описании указать, что изменено и чем проверено. Изменения признаков/моделей требуют
отдельных сопоставимых измерений качества. Результаты прежнего commit не переносить
на новую модель без переобучения. Датасет, checkpoints и bundle не добавлять в Git.
