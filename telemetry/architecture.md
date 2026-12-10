# Архитектура проекта

```mermaid
flowchart TD
    A["Исходный out.zip\nraw и late_delivery"] --> B["prepare_data.py\nметка ERROR и признаки\nlevel и message исключены"]
    B --> C["data/features.parquet\nпризнаки и профиль данных"]
    C <-->|"dvc push / pull"| D["Google Drive\nверсии данных"]
    G["GitHub\nкод и features.parquet.dvc"] --> I["GitHub Actions\npytest и сборка образа при push"]
    C --> E["Compose: pipeline\ntrain / validation / test\nзаполнение пропусков и масштабирование\nлогистическая регрессия"]
    K["config.json\nпризнаки, seed, модель, пороги"] --> E
    E --> F["Volume artifacts\nmodel.joblib, features.json, metrics.json\nthresholds.csv, workload.csv\ndata_profile.json, manifest.json, pipeline.log"]
    F --> P["run_stack.py\nзапись результатов одной транзакцией"]
    P --> H["Compose: db\nPostgreSQL\nmodel_runs и daily_workload"]
    H --> J["Compose: bi\nGrafana\nкачество модели и тревоги по суткам"]
```

Я сохраняю код и DVC-описание данных в Git, а сам Parquet — в DVC-кэше и Google Drive.
Для запуска Compose нужны полученные через `dvc pull` признаки. Контейнер читает их
только для чтения. PostgreSQL хранит результаты, Grafana показывает их на дашборде.
BI запускается после успешного завершения конвейера.

Модель, преобразования и отчёты остаются в отдельном Docker volume. В PostgreSQL
идентификатор расчёта служит ключом: повторный запуск обновляет ту же запись,
а не создаёт дубликаты. Порог выбираю на validation, итоговое качество считаю на test.

Сейчас разделяю записи случайно со стратификацией. Сообщения одного узла могут
попасть в разные части и завысить качество. Для эксплуатации нужны разделение
по узлам и проверка на следующих периодах с новыми инцидентами.
