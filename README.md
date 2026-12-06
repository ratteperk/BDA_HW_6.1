# Обнаружение сбоев по телеметрии — ДЗ 6.2

Я продолжаю проект телеметрии из ДЗ 5.2 и 6.1 вместо задачи оттока из практики:
для него уже проверены признаки, модель и нагрузка на инженера. По измерениям
текущей записи определяю сбой. Метка — `level == ERROR` без учёта регистра.
`level` и `message` исключены из признаков как утечка ответа.

Использую логистическую регрессию: в прошлой работе её PR-AUC была 1.0000,
у XGBoost — 0.9952. Сигнал близок к порогу по `error_rate`, поэтому повторный
тюнинг не выполняю.

## Установка и подготовка данных

Нужны Python 3.12 и Docker Compose. Команды выполняются из корня репозитория.
Исходный `out.zip` по умолчанию находится на один уровень выше.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
python prepare_data.py --archive ../out.zip
```

Скрипт читает raw и late_delivery и сохраняет `data/features.parquet` без полей
с утечкой. Параметры модели, признаки, seed и бюджет тревог заданы в `config.json`.

## DVC

DVC инициализирован, remote Google Drive настроен в `.dvc/config`.
Версия данных фиксируется командами:

```bash
dvc add data/features.parquet
git add data/features.parquet.dvc data/.gitignore
git commit -m "Update telemetry data"
```

Git хранит описание версии, сам Parquet — в DVC-кэше и Google Drive.
Загрузка через `dvc push` выполнена; проверка `dvc status --cloud` подтвердила,
что локальный кэш и remote синхронизированы.

```bash
dvc push  # загрузить версию данных в Google Drive
dvc pull  # получить версию данных из Google Drive
```

Для доступа нужен Google-аккаунт с разрешением на папку и настроенная авторизация.
Я использую собственный OAuth-клиент по [инструкции DVC](https://dvc.org/doc/user-guide/data-management/remote-storage/google-drive#using-a-custom-google-cloud-project-recommended).
Его параметры сохраняю через `dvc remote modify --local`, они не попадают в Git.
Данные также можно восстановить из исходного архива командой подготовки выше.

## Запуск

```bash
docker compose up --build -d
docker compose logs -f pipeline
```

`pipeline` обучает модель и записывает результаты в PostgreSQL (`db`). После
успешного расчёта он завершается с кодом 0, а Grafana (`bi`) продолжает работать.
Дашборд и подключение к базе создаются автоматически.

[Дашборд Grafana](http://localhost:3000/d/telemetry-hw62): логин `admin`,
пароль — `GRAFANA_PASSWORD` из `.env`.

Принудительный пересчёт, повторный запуск с кэшем и остановка:

```bash
docker compose run --rm pipeline --force
docker compose run --rm pipeline
docker compose down
```

Повторный запуск выводит `CACHE HIT`. Запись в базу обновляется по ключу расчёта
без дубликатов. Docker volumes сохраняются после остановки.

Локальный запуск без базы и BI: `python pipeline.py --config config.json`.
Для принудительного пересчёта: `python pipeline.py --force`.

## Проверки

```bash
python -m pytest -q
```

Шесть тестов проверяют подготовку данных, исключение утечки, сохранение модели,
кэш, восстановление повреждённого файла, смену конфигурации, ошибки и нагрузку.
На каждый push и pull request GitHub Actions запускает pytest и сборку образа
по workflow `.github/workflows/ci.yml`. Тесты используют небольшие искусственные
данные и не требуют доступа к Google Drive.

## Артефакты

| Место | Содержимое |
|---|---|
| `data/features.parquet.dvc` | Хеш и размер версии данных |
| Docker volume `artifacts` | Модель с преобразованиями, список признаков, метрики, таблицы порогов и нагрузки, профиль, manifest и лог |
| PostgreSQL | `model_runs`, `daily_workload`, представление `latest_workload` |
| Grafana | Дашборд качества и нагрузки по суткам |

[Архитектурная схема](architecture.md), [отчёт по рефакторингу](refactoring_report.md),
[презентация PDF](presentation.pdf), [презентация HTML](presentation.html).

## Результаты и ограничения

В наборе 1 849 246 записей и 2 697 сбоев. При пороге 0.1 на test:
PR-AUC 1.0000 (average precision), recall 1.0000, precision 0.998148, FP=1, FN=0.

Разбиение 60/20/20 сделано по записям. Сообщения одного узла могут попасть
в разные части и завысить качество. Все сбои относятся к одним суткам.
Для эксплуатации нужны разделение по узлам и новые периоды с другими инцидентами.
Преобразования обучаю только на train, порог выбираю на validation.

При 45 000 узлов получено около 2 664 тревог в сутки инцидента, или 888
на инженера за смену при равномерном потоке. Бюджет — 20. Флаг
`validation_constraints_feasible=false` означает, что порог с нужной полнотой
не укладывается в бюджет. Следующий шаг — объединение повторных уведомлений.
