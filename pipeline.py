"""Воспроизводимый конвейер обнаружения сбоев по телеметрии."""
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
import zipfile

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

LOGGER = logging.getLogger("telemetry")
FILES = ["model.joblib", "features.json", "metrics.json", "thresholds.csv", "workload.csv", "data_profile.json"]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path, writer):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    os.close(fd)
    try:
        writer(Path(name))
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda p: p.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def load_data(archive_path):
    """Читает подготовленный Parquet или исходную телеметрию из ZIP."""
    if Path(archive_path).suffix == ".parquet":
        table = pq.read_table(archive_path)
        metadata = table.schema.metadata or {}
        if b"telemetry_profile" not in metadata:
            raise ValueError("В Parquet нет профиля данных; используйте prepare_data.py")
        profile = json.loads(metadata[b"telemetry_profile"])
        frame = table.to_pandas()
        required = {"ts", "node_id", "failure"}
        if required - set(frame.columns) or not frame["failure"].isin([0, 1]).all():
            raise ValueError("Некорректная схема или метка в Parquet")
        frame["ts"] = pd.to_datetime(frame["ts"], errors="raise")
        if frame[list(required)].isna().any().any():
            raise ValueError("Пропуски в ts/node_id/failure")
        if profile["rows"] != len(frame) or profile["source_nodes"] <= 0:
            raise ValueError("Профиль Parquet не соответствует данным")
        if {"level", "message"} & set(frame.columns):
            raise ValueError("В подготовленных данных не должно быть level/message")
        LOGGER.info("Признаки из Parquet: %s", profile)
        return frame, profile
    with zipfile.ZipFile(archive_path) as archive:
        names = sorted(n for n in archive.namelist() if n.startswith("out/raw/telemetry/") and n.endswith("/telemetry.jsonl"))
        late = sorted(n for n in archive.namelist() if n.startswith("out/late_delivery/telemetry/") and n.endswith("/telemetry.jsonl"))
        if not names:
            raise ValueError("В архиве нет out/raw/telemetry/*/telemetry.jsonl")
        frames = []
        for name in names + late:
            with archive.open(name) as stream:
                frames.append(pd.read_json(stream, lines=True))
        dictionaries = sorted(n for n in archive.namelist() if n.startswith("out/raw/dictionaries/nodes_snapshot_") and n.endswith(".csv"))
        if not dictionaries:
            raise ValueError("Не найден справочник узлов для пересчёта нагрузки")
        with archive.open(dictionaries[0]) as stream:
            nodes = pd.read_csv(stream, usecols=["node_id"])["node_id"].nunique()
    frame = pd.concat(frames, ignore_index=True)
    required = {"ts", "node_id", "level", "load_pct", "active_sessions", "error_rate", "latency_ms", "temperature_c"}
    if required - set(frame.columns):
        raise ValueError(f"Отсутствуют колонки: {required - set(frame.columns)}")
    frame["ts"] = pd.to_datetime(frame["ts"], errors="raise")
    if frame[["ts", "node_id", "level"]].isna().any().any():
        raise ValueError("Пропуски в ts/node_id/level")
    levels = frame["level"].str.upper()
    if not levels.isin(["INFO", "WARN", "ERROR"]).all():
        raise ValueError("Неизвестный уровень телеметрии")
    frame["failure"] = levels.eq("ERROR").astype("int8")
    frame["hour"] = frame["ts"].dt.hour
    frame["dayofweek"] = frame["ts"].dt.dayofweek
    profile = {"rows": len(frame), "files": len(names) + len(late), "late_files": len(late),
               "source_nodes": int(nodes), "days": int(frame["ts"].dt.normalize().nunique()),
               "failures": int(frame["failure"].sum()),
               "failure_days": sorted(frame.loc[frame.failure.eq(1), "ts"].dt.strftime("%Y-%m-%d").unique().tolist()),
               "literal_lowercase_errors": int(frame["level"].eq("error").sum())}
    LOGGER.info("Данные: %s", profile)
    return frame, profile


def preprocess(frame, config):
    features = config["features"]
    allowed = {"load_pct", "active_sessions", "error_rate", "latency_ms", "temperature_c", "hour", "dayofweek"}
    if not features or len(features) != len(set(features)) or set(features) - allowed:
        raise ValueError("Некорректный список признаков; level/message/ts/node_id запрещены")
    test, val = config["test_size"], config["val_size"]
    if not (0 < test < 1 and 0 < val < 1 and test + val < 1):
        raise ValueError("Доли validation/test должны быть положительны, сумма < 1")
    X = frame[features].apply(pd.to_numeric, errors="raise").astype("float32")
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Бесконечные значения в признаках")
    y = frame["failure"]
    # Записи одного узла могут попасть в разные части; для эксплуатации нужен group split.
    idx_train_val, idx_test = train_test_split(np.arange(len(frame)), test_size=test, stratify=y, random_state=config["random_state"])
    idx_train, idx_val = train_test_split(idx_train_val, test_size=val / (1 - test), stratify=y.iloc[idx_train_val], random_state=config["random_state"])
    splits = {name: (X.iloc[idx], y.iloc[idx], idx) for name, idx in [("train", idx_train), ("validation", idx_val), ("test", idx_test)]}
    for name, (_, labels, _) in splits.items():
        if labels.nunique() != 2:
            raise ValueError(f"В {name} должны присутствовать оба класса")
        LOGGER.info("%s: %d строк, %d сбоев", name, len(labels), labels.sum())
    return splits


def train_model(X_train, y_train, params):
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          StandardScaler(), LogisticRegression(**params))
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        model.fit(X_train, y_train)
    LOGGER.info("Обучение завершено за %.3f с", time.perf_counter() - start)
    if np.max(model[-1].n_iter_) >= params["max_iter"]:
        raise RuntimeError("Логистическая регрессия не сошлась")
    return model


def workload(frame, indices, labels, pred, source_nodes, config):
    part = frame.iloc[indices][["ts"]].copy()
    truth = np.asarray(labels)
    part["alerts"] = pred
    part["false_alerts"] = pred * (1 - truth)
    part["missed"] = (1 - pred) * truth
    part["day"] = part.ts.dt.strftime("%Y-%m-%d")
    population = frame.ts.dt.strftime("%Y-%m-%d").value_counts()
    daily = part.groupby("day").agg(sample_rows=("alerts", "size"), alerts=("alerts", "sum"), false_alerts=("false_alerts", "sum"), missed=("missed", "sum"))
    if len(daily) != len(population):
        raise ValueError("Выборка не покрывает все сутки")
    scale = population.reindex(daily.index) / daily.sample_rows * config["fleet_nodes"] / source_nodes
    for col in ["alerts", "false_alerts", "missed"]:
        daily[col] = daily[col] * scale
    daily["alerts_per_engineer_shift_average"] = daily.alerts / config["shifts_per_day"] / config["engineers_per_shift"]
    budget = config["alert_budget_per_engineer_shift"]
    daily["within_daily_budget"] = daily.alerts <= budget * config["shifts_per_day"] * config["engineers_per_shift"]
    return daily.reset_index()


def score(labels, probability, threshold):
    pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {"roc_auc": float(roc_auc_score(labels, probability)),
            "pr_auc": float(average_precision_score(labels, probability)),
            "f1": float(f1_score(labels, pred, zero_division=0)),
            "precision": float(precision_score(labels, pred, zero_division=0)),
            "recall": float(recall_score(labels, pred, zero_division=0)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def evaluate(model, splits, frame, profile, config):
    cfg = config["monitoring"]
    if any(cfg[k] <= 0 for k in ["fleet_nodes", "engineers_per_shift", "shifts_per_day", "alert_budget_per_engineer_shift"]):
        raise ValueError("Параметры смены должны быть положительными")
    if not cfg["thresholds"] or any(not 0 < t <= 1 for t in cfg["thresholds"]):
        raise ValueError("Пороги должны лежать в (0, 1]")
    X_val, y_val, idx_val = splits["validation"]
    with threadpool_limits(limits=1):
        probability = model.predict_proba(X_val)[:, 1]
    rows = []
    for threshold in sorted(set(cfg["thresholds"])):
        values = score(y_val, probability, threshold)
        daily = workload(frame, idx_val, y_val, (probability >= threshold).astype(int), profile["source_nodes"], cfg)
        rows.append({"threshold": threshold, **values,
                     "cost": values["fp"] * cfg["cost_fp"] + values["fn"] * cfg["cost_fn"],
                     "peak_alerts_day": float(daily.alerts.max()), "budget_ok": bool(daily.within_daily_budget.all())})
    table = pd.DataFrame(rows)
    recall_ok = table[table.recall >= cfg["recall_target"]]
    feasible = recall_ok[recall_ok.budget_ok]
    candidates = feasible if len(feasible) else recall_ok if len(recall_ok) else table
    selected = candidates.sort_values(["cost", "threshold"], ascending=[True, False]).iloc[0]
    threshold = float(selected.threshold)
    metrics = {"model": "LogisticRegression", "threshold": threshold,
               "validation": score(y_val, probability, threshold),
               "validation_constraints_feasible": bool(len(feasible)),
               "split_rows": {k: len(v[1]) for k, v in splits.items()}}
    X_test, y_test, idx_test = splits["test"]
    with threadpool_limits(limits=1):
        test_probability = model.predict_proba(X_test)[:, 1]
    metrics["test"] = score(y_test, test_probability, threshold)
    daily = workload(frame, idx_test, y_test, (test_probability >= threshold).astype(int), profile["source_nodes"], cfg)
    metrics["workload"] = {"fleet_nodes": cfg["fleet_nodes"], "mean_alerts_day": float(daily.alerts.mean()),
                           "mean_false_alerts_day": float(daily.false_alerts.mean()),
                           "peak_alerts_day": float(daily.alerts.max()),
                           "peak_day_mean_alerts_per_engineer_shift": float(daily.alerts_per_engineer_shift_average.max()),
                           "budget_per_engineer_shift": cfg["alert_budget_per_engineer_shift"],
                           "daily_budget_ok": bool(daily.within_daily_budget.all())}
    LOGGER.info("Порог %.3f, test=%s, нагрузка=%s", threshold, metrics["test"], metrics["workload"])
    return metrics, table, daily


def save_artifacts(model, features, metrics, table, daily, profile, output, fingerprint, provenance):
    atomic_write(output / "model.joblib", lambda p: joblib.dump(model, p))
    write_json(output / "features.json", features)
    write_json(output / "metrics.json", metrics)
    write_json(output / "data_profile.json", profile)
    atomic_write(output / "thresholds.csv", lambda p: table.to_csv(p, index=False))
    atomic_write(output / "workload.csv", lambda p: daily.to_csv(p, index=False))
    write_json(output / "manifest.json", {"fingerprint": fingerprint, "provenance": provenance,
                                        "checksums": {name: digest(output / name) for name in FILES}})
    LOGGER.info("Сохранены артефакты: %s", output)


def run_pipeline(config_path, data_path=None, output_path=None, force=False):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    base = config_path.parent
    archive = Path(data_path).resolve() if data_path else (base / config["data"]["archive_path"]).resolve()
    output = Path(output_path).resolve() if output_path else (base / config["artifacts"]["directory"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    log_config = config["logging"]
    handlers = [logging.StreamHandler(), logging.FileHandler(output / log_config["file"], mode="w", encoding="utf-8")]
    LOGGER.setLevel(log_config["level"])
    for handler in LOGGER.handlers[:]:
        handler.close()
        LOGGER.removeHandler(handler)
    for handler in handlers:
        handler.setFormatter(logging.Formatter(log_config["format"]))
        LOGGER.addHandler(handler)
    with (output / ".pipeline.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            versions = {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl", "pyarrow"]}
            versions["python"] = platform.python_version()
            semantic_config = {k: v for k, v in config.items() if k not in {"data", "artifacts", "logging"}}
            provenance = {"archive_sha256": digest(archive), "code_sha256": digest(__file__), "config": semantic_config, "versions": versions}
            fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
            manifest_path = output / "manifest.json"
            if not force and manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text())
                    valid = manifest["fingerprint"] == fingerprint and all(
                        (output / n).is_file() and digest(output / n) == manifest["checksums"][n] for n in FILES)
                except (ValueError, KeyError, OSError):
                    valid = False
                if valid:
                    LOGGER.info("CACHE HIT: данные, код, конфигурация и артефакты не изменились")
                    return json.loads((output / "metrics.json").read_text())
            LOGGER.info("Запуск конвейера; fingerprint=%s", fingerprint)
            frame, profile = load_data(archive)
            splits = preprocess(frame, config["preprocessing"])
            model = train_model(*splits["train"][:2], config["model"])
            metrics, table, daily = evaluate(model, splits, frame, profile, config)
            save_artifacts(model, config["preprocessing"]["features"], metrics, table, daily, profile, output, fingerprint, provenance)
            return metrics
        except Exception:
            LOGGER.exception("Конвейер завершился с ошибкой")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--data", help="Путь к features.parquet или out.zip; перекрывает конфиг")
    parser.add_argument("--output", help="Каталог артефактов; перекрывает конфиг")
    parser.add_argument("--force", action="store_true", help="Пересчитать даже при валидном кэше")
    args = parser.parse_args()
    print(json.dumps(run_pipeline(args.config, args.data, args.output, args.force), ensure_ascii=False, indent=2))
