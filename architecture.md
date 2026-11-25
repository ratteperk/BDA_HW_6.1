# Архитектура конвейера телеметрии

```mermaid
flowchart TD
    A["Источник: ../out.zip"] --> B["Загрузка: load_data\nraw/telemetry + late_delivery/telemetry\nсправочник узлов"]
    C["config.json\nпризнаки, seed, модель, пороги, бюджет"] --> B
    B --> D["Подготовка: preprocess\nметка ERROR без учёта регистра\nразбиение 60/20/20"]
    D --> E["Обучение: train_model\ntrain: imputer → scaler → LogisticRegression"]
    C --> D
    C --> E
    E --> F["Оценка: evaluate\nvalidation: выбор порога по стоимости, recall и бюджету\ntest: итоговая оценка и нагрузка по суткам"]
    D --> F
    C --> F
    F --> G["Сохранение: save_artifacts\nвременный файл → os.replace\nmanifest.json последним"]
    G --> H["artifacts/\nmodel.joblib, features.json, metrics.json\nthresholds.csv, workload.csv, data_profile.json\nmanifest.json, pipeline.log"]
    A --> I["Контроль запуска: SHA-256 данных + кода + конфигурации + версий"]
    C --> I
    I --> J{"Кэш и все контрольные суммы совпали?"}
    J -->|да| H
    J -->|нет| B
```

Я разделил конвейер на загрузку, подготовку, обучение, оценку и сохранение результатов.
Исходный ZIP я читаю без распаковки;
`message`, `level`, `node_id`, `ts` не поступают в модель. `ts` используется для календарных
признаков и отчёта нагрузки, `node_id` — только для проверки данных.

Модель я сохраняю вместе с imputer и scaler в одном sklearn Pipeline: преобразования
обучаю только на train и повторяю при применении модели. Порог записываю в `metrics.json`,
порядок признаков — в `features.json`. Файл `manifest.json` фиксирует версии и хеши.
Блокировка `.pipeline.lock` исключает одновременную запись двух запусков в один каталог.

В Docker код находится в `/app`, архив монтируется в `/data/out.zip:ro`, результаты —
в `/artifacts`. Контейнер и локальный запуск используют один `pipeline.py`.
