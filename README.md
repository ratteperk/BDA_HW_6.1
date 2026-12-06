# Обнаружение сбоев по телеметрии — ДЗ 6.2

В практике рассматривался прогноз оттока. Я продолжаю свой проект телеметрии из
ДЗ 5.2 и 6.1: для него уже проверены признаки, модель и нагрузка на инженера.
Моя цель — обнаружить сбой по измерениям записи. Проверить прогноз будущих сбоев
по этим данным нельзя: все сбои относятся к одним суткам.

Метка — `level == ERROR` без учёта регистра. Поля `level` и `message` я исключил
из признаков как утечку ответа. Выбрал логистическую регрессию: в прошлой работе
её PR-AUC была 1.0000, у XGBoost — 0.9952. Сигнал близок к порогу по `error_rate`,
поэтому повторный тюнинг я не выполняю.

## Установка и данные

Все команды выполняю из корня этого репозитория. Нужны Python 3.12 и Docker Compose.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
dvc pull
cp .env.example .env
```

При первом обращении к Google Drive DVC запросит вход в аккаунт с доступом к папке.
Настройка remote сохранена в `.dvc/config`, пароли и локальные настройки — вне Git.
Если стандартное приложение DVC блокируется Google, нужен собственный OAuth-клиент:
его параметры задаются через `dvc remote modify --local`, по [инструкции DVC](https://dvc.org/doc/user-guide/data-management/remote-storage/google-drive).

Я выполнил `dvc init` и `dvc add data/features.parquet`. В Git хранится
`data/features.parquet.dvc`, сам Parquet — в DVC-кэше. Remote указывает на
[папку BDA_DVC](https://drive.google.com/drive/folders/1Eif8gMiWkEMEtuz4xHpxUYNH350JnzEN).
Перед сдачей данные нужно загрузить командой `dvc push`, после входа в Google.

Если исходный `out.zip` находится на один уровень выше репозитория, признаки
можно подготовить заново без скачивания:

```bash
python prepare_data.py --archive ../out.zip
dvc add data/features.parquet
dvc push
git add data/features.parquet.dvc data/.gitignore
git commit -m "Update telemetry data"
```

`prepare_data.py` читает raw и late_delivery, исключает поля с утечкой и сохраняет
профиль данных в метаданных Parquet.

## Запуск

```bash
docker compose up --build -d
docker compose logs -f pipeline
```

В Compose три сервиса: `pipeline` обучает модель, `db` хранит результаты в
PostgreSQL, `bi` показывает их в Grafana. После успешного расчёта `pipeline`
завершается с кодом 0. База и BI продолжают работать.

Дашборд: [http://localhost:3000/d/telemetry-hw62](http://localhost:3000/d/telemetry-hw62).
Логин — `admin`, пароль — значение `GRAFANA_PASSWORD` из `.env`.
Дашборд и подключение к базе создаются автоматически.

Проверка пересчёта и кэша:

```bash
docker compose run --rm pipeline --force
docker compose run --rm pipeline
```

При втором запуске появляется `CACHE HIT`. Запись в базу обновляется по
идентификатору расчёта, поэтому повторный запуск не создаёт дубликатов.
Для остановки сервисов: `docker compose down`. Docker volumes сохраняются.

Локальный запуск без базы и BI:

```bash
python pipeline.py --config config.json
python pipeline.py --force
```

## Проверки и GitHub Actions

```bash
python -m pytest -q
```

Шесть тестов проверяют подготовку данных, исключение утечки, сохранение модели,
идемпотентность, восстановление повреждённого файла, смену конфигурации, ошибки
загрузки и пересчёт нагрузки. Для тестов используются небольшие искусственные
данные, поэтому доступ к Drive в CI не требуется.

На каждый push и pull request workflow `.github/workflows/ci.yml` запускает pytest
и собирает Docker-образ. Результат виден во вкладке Actions на GitHub.

## Артефакты и схема

| Место | Что хранится |
|---|---|
| `data/features.parquet` | Версия признаков под управлением DVC |
| `data/features.parquet.dvc` | Хеш и размер версии данных в Git |
| Docker volume `artifacts` | Модель с преобразованиями, список признаков, метрики, таблицы порогов и нагрузки, профиль, manifest и лог |
| PostgreSQL | Таблицы `model_runs`, `daily_workload` и представление `latest_workload` |
| Grafana | Дашборд качества модели и нагрузки по суткам |

Схема конвейера — [architecture.md](architecture.md).
Описание рефакторинга из ДЗ 6.1 — [refactoring_report.md](refactoring_report.md).

## Результат и ограничения

На полном наборе: 1 849 246 записей, 2 697 сбоев, порог 0.1. На test:
PR-AUC 1.0000, recall 1.0000, precision 0.998148, FP=1, FN=0.
PR-AUC здесь означает average precision.

Я сохраняю разбиение 60/20/20 по записям для сравнения с ДЗ 6.1. Сообщения одного
узла могут попасть в разные части и завысить качество. Для эксплуатации нужны
разделение по узлам (group split) и проверка на новых периодах. Заполнение пропусков
и масштабирование обучаю только на train, порог выбираю на validation.

При 45 000 узлов средняя нагрузка составляет 29.65 тревоги в сутки, а в сутки
инцидента — около 2 664. При трёх сменах это примерно 888 тревог на инженера
за смену при равномерном потоке. Заданный бюджет — 20. Поэтому сохраняю
`validation_constraints_feasible=false`: порог с нужной полнотой не решает
перегрузку. Следующий шаг — объединить повторные уведомления и проверить новые
инциденты.

## Защита

[Презентация в PDF](presentation.pdf) содержит шесть слайдов по плану задания.
[HTML-версию](presentation.html) можно открыть в браузере и переключать слайды
стрелками. Для демо я показываю запуск Compose, дашборд, повторный запуск с кэшем
и результат workflow во вкладке Actions.
