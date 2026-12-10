"""Обучение и проверка прогноза оттока абонентов на 30 дней."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import tempfile
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from prepare_data import NUMERIC_FEATURES, FORBIDDEN, sha256

LOGGER = logging.getLogger("churn")
FILES = ["model.joblib", "models/logistic_regression.joblib", "models/hist_gradient_boosting.joblib",
         "features.json", "metrics.json", "model_comparison.csv", "predictions.parquet",
         "data_profile.json", "monitoring.json"]
REPORT_FILES = ["report.md", "eda_summary.csv", "class_balance.png", "activity_ratio.png",
                "model_comparison.png", "top100_test.csv", "model_comparison.csv", "metrics.json", "data_profile.json"]


class QualityGateError(ValueError):
    pass


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    os.close(fd)
    try:
        writer(Path(temporary))
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda p: p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def load_data(path):
    table = pq.read_table(path)
    metadata = table.schema.metadata or {}
    if b"churn_profile" not in metadata:
        raise QualityGateError("Нет профиля оттока; выполните prepare_data.py")
    profile = json.loads(metadata[b"churn_profile"])
    frame = table.to_pandas()
    required = {"subscriber_key", "churn_30d", "as_of", "region_id"} | set(NUMERIC_FEATURES)
    if required - set(frame.columns):
        raise QualityGateError(f"Не хватает колонок: {sorted(required - set(frame.columns))}")
    if frame.subscriber_key.isna().any() or frame.subscriber_key.duplicated().any():
        raise QualityGateError("subscriber_key должен быть заполнен и уникален")
    if not frame.churn_30d.isin([0, 1]).all() or frame.churn_30d.nunique() != 2:
        raise QualityGateError("В метке должны быть оба класса 0 и 1")
    if len(frame) != profile["rows"] or int(frame.churn_30d.sum()) != profile["positives"]:
        raise QualityGateError("Профиль не соответствует данным")
    as_of = pd.Timestamp(profile["as_of"])
    if profile["horizon_days"] != 30 or not pd.to_datetime(frame.as_of).eq(as_of).all():
        raise QualityGateError("Некорректная дата или горизонт прогноза")
    for key in ["max_event_ts", "max_ingest_ts", "max_ticket_ts"]:
        if profile.get(key) and pd.Timestamp(profile[key]) >= as_of:
            raise QualityGateError("В признаки попала информация после отсечки")
    if {"status", "retention_contact", "churn_day_index", "churned"} & set(frame.columns):
        raise QualityGateError("В данных есть поля с утечкой")
    LOGGER.info("Данные: %d абонентов, %d будущих уходов, отсечка %s", len(frame), frame.churn_30d.sum(), as_of.date())
    return frame, profile


def preprocess(frame, config, quality):
    X = frame[NUMERIC_FEATURES].apply(pd.to_numeric, errors="raise").astype("float32")
    if np.isinf(X.to_numpy()).any() or (X < 0).any().any():
        raise QualityGateError("Признаки должны быть неотрицательны и конечны")
    if X.isna().mean().max() > quality["max_missing_fraction"]:
        raise QualityGateError("Превышен порог пропусков в признаках")
    test_size, val_size = config["test_size"], config["val_size"]
    if not (0 < test_size < 1 and 0 < val_size < 1 and test_size + val_size < 1):
        raise QualityGateError("Некорректные доли разбиения")
    y = frame.churn_30d
    train_val, test = train_test_split(np.arange(len(frame)), test_size=test_size, stratify=y, random_state=config["random_state"])
    train, val = train_test_split(train_val, test_size=val_size / (1 - test_size), stratify=y.iloc[train_val], random_state=config["random_state"])
    splits = {name: (X.iloc[idx], y.iloc[idx], idx) for name, idx in [("train", train), ("validation", val), ("test", test)]}
    for name, (_, labels, idx) in splits.items():
        if labels.nunique() != 2:
            raise QualityGateError(f"В {name} отсутствует один из классов")
        LOGGER.info("%s: %d абонентов, %d уходов", name, len(idx), labels.sum())
    return splits


def train_model(X_train, y_train, name, params):
    steps = [SimpleImputer(strategy="median", keep_empty_features=True),
             FunctionTransformer(np.log1p, feature_names_out="one-to-one")]
    if name == "logistic_regression":
        steps += [StandardScaler(), LogisticRegression(**params)]
    elif name == "hist_gradient_boosting":
        steps += [HistGradientBoostingClassifier(**params)]
    else:
        raise ValueError(f"Неизвестная модель: {name}")
    model = make_pipeline(*steps)
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        model.fit(X_train, y_train)
    elapsed = time.perf_counter() - started
    LOGGER.info("%s: обучение %.2f с", name, elapsed)
    if name == "logistic_regression" and model[-1].n_iter_.max() >= params["max_iter"]:
        raise QualityGateError("Логистическая регрессия не сошлась")
    return model, elapsed


def best_threshold(labels, probability):
    precision, recall, thresholds = precision_recall_curve(labels, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def score(labels, probability, threshold):
    pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {"roc_auc": float(roc_auc_score(labels, probability)),
            "pr_auc": float(average_precision_score(labels, probability)),
            "f1": float(f1_score(labels, pred, zero_division=0)),
            "precision": float(precision_score(labels, pred, zero_division=0)),
            "recall": float(recall_score(labels, pred, zero_division=0)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def check_model_quality(validation, prevalence, quality):
    if validation["roc_auc"] < quality["min_validation_roc_auc"]:
        raise QualityGateError("Quality gate: validation ROC-AUC ниже порога")
    if validation["pr_auc"] < prevalence * quality["min_pr_auc_over_prevalence"]:
        raise QualityGateError("Quality gate: PR-AUC недостаточно выше доли оттока")


def evaluate(models, splits, frame, profile, config, fit_times):
    X_val, y_val, _ = splits["validation"]
    results = {}
    with threadpool_limits(limits=1):
        for name, model in models.items():
            p = model.predict_proba(X_val)[:, 1]
            threshold = best_threshold(y_val, p)
            results[name] = {"threshold": threshold, "validation": score(y_val, p, threshold)}
        baseline = "logistic_regression"
        boosted = "hist_gradient_boosting"
        selected = boosted if results[boosted]["validation"]["pr_auc"] > results[baseline]["validation"]["pr_auc"] + 0.001 else baseline
        check_model_quality(results[selected]["validation"], float(y_val.mean()), config["quality"])
        X_test, y_test, idx_test = splits["test"]
        for name, model in models.items():
            results[name]["test"] = score(y_test, model.predict_proba(X_test)[:, 1], results[name]["threshold"])
        probability = models[selected].predict_proba(frame[NUMERIC_FEATURES].astype("float32"))[:, 1]
    predictions = frame[["subscriber_key", "region_id", "as_of", "churn_30d"]].copy()
    predictions["split"] = "train"
    for name, (_, _, idx) in splits.items(): predictions.loc[idx, "split"] = name
    predictions["churn_probability"] = probability
    predictions["predicted_churn"] = (probability >= results[selected]["threshold"]).astype(int)
    predictions["horizon_end_exclusive"] = profile["horizon_end_exclusive"]
    top = predictions[predictions.split.eq("test")].sort_values(["churn_probability", "subscriber_key"], ascending=[False, True]).head(config["monitoring"]["top_clients"])
    top_metrics = {"clients": len(top), "actual_churn": int(top.churn_30d.sum()),
                   "precision": float(top.churn_30d.mean()), "recall": float(top.churn_30d.sum() / y_test.sum())}
    metrics = {"task": "churn_30d", "as_of": profile["as_of"], "horizon_days": 30,
               "horizon_end_exclusive": profile["horizon_end_exclusive"], "selected_model": selected,
               "threshold": results[selected]["threshold"], "validation": results[selected]["validation"],
               "test": results[selected]["test"], "quality_gate_passed": True,
               "test_prevalence": float(y_test.mean()), "top100_test": top_metrics,
               "split_rows": {k: len(v[1]) for k, v in splits.items()}}
    comparison = pd.DataFrame([{"model": name, "validation_pr_auc": values["validation"]["pr_auc"],
                                **values["test"], "threshold": values["threshold"], "fit_seconds": fit_times[name]}
                               for name, values in results.items()])
    return metrics, comparison, predictions, top


def psi(reference, current):
    cutpoints = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))[1:-1]
    edges = np.r_[-np.inf, cutpoints, np.inf]
    first = np.maximum(np.histogram(reference, bins=edges)[0] / len(reference), 1e-6)
    second = np.maximum(np.histogram(current, bins=edges)[0] / len(current), 1e-6)
    return float(np.sum((second - first) * np.log(second / first)))


def build_reports(frame, profile, splits, metrics, comparison, top, reports):
    reports.mkdir(parents=True, exist_ok=True)
    train = frame.iloc[splits["train"][2]]
    summary = train.groupby("churn_30d")[NUMERIC_FEATURES].mean().T
    summary.columns = ["stayed_mean", "churned_mean"]
    summary.to_csv(reports / "eda_summary.csv", index_label="feature")
    plt.rcParams.update({"font.size": 11})
    fig, axis = plt.subplots(figsize=(7, 4))
    counts = frame.churn_30d.value_counts().reindex([0, 1])
    axis.bar(["Остались", "Ушли за 30 дней"], counts, color=["#7800ff", "#ff4f12"])
    axis.set_ylabel("Абоненты")
    axis.set_title(f"Доля оттока: {profile['prevalence']:.2%}")
    fig.tight_layout(); fig.savefig(reports / "class_balance.png", dpi=160); plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 4))
    groups = [train.loc[train.churn_30d.eq(label), "activity_ratio"].clip(upper=4) for label in [0, 1]]
    axis.boxplot(groups, tick_labels=["Остались", "Будущий отток"], showfliers=False)
    axis.set_ylabel("Активность последних 30 дней / предыдущих 30 дней")
    axis.set_title("EDA только на train; значения для рисунка ограничены 4")
    fig.tight_layout(); fig.savefig(reports / "activity_ratio.png", dpi=160); plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.bar(["Логистическая регрессия", "Градиентный бустинг"], comparison.pr_auc, color=["#7800ff", "#ff4f12"])
    axis.axhline(metrics["test_prevalence"], color="gray", linestyle="--", label="Доля оттока")
    axis.set_ylabel("PR-AUC (average precision), test"); axis.legend()
    fig.tight_layout(); fig.savefig(reports / "model_comparison.png", dpi=160); plt.close(fig)
    comparison.to_csv(reports / "model_comparison.csv", index=False)
    write_json(reports / "metrics.json", metrics)
    write_json(reports / "data_profile.json", profile)
    top.to_csv(reports / "top100_test.csv", index=False)
    rows = comparison.round(5).to_csv(index=False)
    text = f'''# Прогноз оттока на 30 дней

Я считаю признаки до {profile['as_of']}. Метка — уход в интервале
[{profile['as_of']}, {profile['horizon_end_exclusive']}). Уже ушедшие до отсечки исключены.
Источник — синтетические CDR и обращения в поддержку. Истинная дата ухода нужна
только для когорты и метки, в признаки она не входит.

## Данные и EDA

В выборке {profile['rows']:,} абонентов, будущих уходов {profile['positives']:,}
({profile['prevalence']:.2%}). До отсечки уже ушли {profile['excluded_early_churn']:,}.
CDR: {profile['cdr_files']} файлов, включая {profile['late_files']} late_delivery.
Удалено {profile['duplicate_cdr_rows']:,} дубликатов CDR и {profile['removed_rows']:,}
повреждённых или недоступных к отсечке строк. Признаки есть и у абонентов без событий.
Последнее событие: {profile['max_event_ts']}, последнее поступление: {profile['max_ingest_ts']}.
Поля status, retention_contact, тексты и исходы обращений исключены.

![Баланс классов](class_balance.png)

![Изменение активности на train](activity_ratio.png)

Средние признаки по классам на train: [eda_summary.csv](eda_summary.csv).
Рисунки описывают данные, но не доказывают причинную связь с оттоком.

## Сравнение двух подходов

```csv
{rows}```

![PR-AUC моделей](model_comparison.png)

Модель выбрана по validation PR-AUC до расчёта тестовых метрик: {metrics['selected_model']}.
Если выигрыш бустинга на validation не больше 0.001, я оставляю регрессию.
Тюнинг не выполнялся. В таблице приведено время обучения каждой модели.
Порог {metrics['threshold']:.5f} максимизирует F1 на validation.
На test ROC-AUC={metrics['test']['roc_auc']:.4f}, PR-AUC={metrics['test']['pr_auc']:.4f},
F1={metrics['test']['f1']:.4f}, Recall={metrics['test']['recall']:.4f}.

## Список для проверки колл-центром

В топ-{len(top)} на test реально ушли {metrics['top100_test']['actual_churn']} клиентов.
Precision@100={metrics['top100_test']['precision']:.2%}, Recall@100={metrics['top100_test']['recall']:.2%}.
Это ретроспективная проверка на клиентах, не участвовавших в обучении.
Список: [top100_test.csv](top100_test.csv). Он не доказывает эффект удержания:
для этого нужно сравнение с контрольной группой.

## Надёжность и ограничения

Одна строка соответствует одному абоненту, train/validation/test не пересекаются
по subscriber_key. Период прогнозирования один: проверка на следующем времени
ещё нужна. Данные синтетические. Оценка не означает готовность к промышленному
применению. Quality gates останавливают расчёт при неверной схеме, метке,
пересечении даты отсечки, недопустимых значениях или низком качестве validation.
'''
    (reports / "report.md").write_text(text, encoding="utf-8")


def run_pipeline(config_path, data_path=None, output_path=None, force=False, reports_path=None):
    started = time.perf_counter()
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    base = config_path.parent
    source = Path(data_path).resolve() if data_path else base / config["data"]["features_path"]
    output = Path(output_path).resolve() if output_path else base / config["artifacts"]["directory"]
    reports = Path(reports_path).resolve() if reports_path else base / "reports"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".pipeline.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for handler in LOGGER.handlers[:]: handler.close(); LOGGER.removeHandler(handler)
        for handler in [logging.StreamHandler(), logging.FileHandler(output / config["logging"]["file"], mode="w", encoding="utf-8")]:
            handler.setFormatter(logging.Formatter(config["logging"]["format"])); LOGGER.addHandler(handler)
        LOGGER.setLevel(config["logging"]["level"])
        try:
            versions = {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scikit-learn", "joblib", "pyarrow", "matplotlib"]}
            versions["python"] = platform.python_version()
            provenance = {"data_sha256": sha256(source), "code_sha256": sha256(__file__),
                          "prepare_code_sha256": sha256(base / "prepare_data.py"), "config": config, "versions": versions}
            fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
            manifest_path = output / "manifest.json"
            if manifest_path.exists() and not force:
                manifest = json.loads(manifest_path.read_text())
                valid = manifest.get("fingerprint") == fingerprint
                valid &= all((output / name).is_file() and sha256(output / name) == manifest.get("checksums", {}).get(name) for name in FILES)
                valid &= all((reports / name).is_file() and sha256(reports / name) == manifest.get("reports", {}).get(name) for name in REPORT_FILES)
                if valid:
                    LOGGER.info("CACHE HIT: данные, код, конфигурация и артефакты не изменились")
                    return json.loads((output / "metrics.json").read_text())
            LOGGER.info("Запуск прогноза оттока: %s", fingerprint)
            frame, profile = load_data(source)
            splits = preprocess(frame, config["preprocessing"], config["quality"])
            models, fit_times = {}, {}
            for name, params in config["models"].items():
                models[name], fit_times[name] = train_model(*splits["train"][:2], name, params)
            metrics, comparison, predictions, top = evaluate(models, splits, frame, profile, config, fit_times)
            build_reports(frame, profile, splits, metrics, comparison, top, reports)
            drifts = {name: psi(splits["train"][0][name].fillna(0), splits["test"][0][name].fillna(0)) for name in NUMERIC_FEATURES}
            monitoring = {"runtime_sec": time.perf_counter() - started, "max_psi_train_test": max(drifts.values()),
                          "psi_by_feature": drifts, "missing_fraction": float(frame[NUMERIC_FEATURES].isna().mean().max()),
                          "validation_pr_auc": metrics["validation"]["pr_auc"], "errors": 0,
                          "note": "PSI train/test одного среза; временной дрейф не измерен", "alerts": []}
            if monitoring["runtime_sec"] > config["monitoring"]["max_runtime_sec"]: monitoring["alerts"].append("Превышено время расчёта")
            if monitoring["max_psi_train_test"] > config["monitoring"]["max_psi"]: monitoring["alerts"].append("PSI выше порога")
            for name, model in models.items(): atomic_write(output / f"models/{name}.joblib", lambda p, m=model: joblib.dump(m, p))
            atomic_write(output / "model.joblib", lambda p: joblib.dump(models[metrics["selected_model"]], p))
            atomic_write(output / "predictions.parquet", lambda p: predictions.to_parquet(p, index=False))
            atomic_write(output / "model_comparison.csv", lambda p: comparison.to_csv(p, index=False))
            for name, value in [("metrics.json", metrics), ("features.json", NUMERIC_FEATURES), ("data_profile.json", profile), ("monitoring.json", monitoring)]:
                write_json(output / name, value)
            write_json(manifest_path, {"fingerprint": fingerprint, "provenance": provenance,
                                      "checksums": {n: sha256(output / n) for n in FILES},
                                      "reports": {n: sha256(reports / n) for n in REPORT_FILES}})
            LOGGER.info("Готово: %s; test=%s; top100=%s", metrics["selected_model"], metrics["test"], metrics["top100_test"])
            return metrics
        except Exception:
            LOGGER.exception("Конвейер остановлен")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--data")
    parser.add_argument("--output")
    parser.add_argument("--reports")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_pipeline(args.config, args.data, args.output, args.force, args.reports), ensure_ascii=False, indent=2))
