"""Расчёт оттока, новый прогноз и запись результатов в PostgreSQL."""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import time

import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

from pipeline import run_pipeline
from predict import predict
from prepare_data import sha256


def publish_results(output, database_url, scoring_path):
    output = Path(output)
    metrics = json.loads((output / "metrics.json").read_text())
    monitor = json.loads((output / "monitoring.json").read_text())
    forecast_info = json.loads((output / "forecast_info.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    run_id = hashlib.sha256((manifest["fingerprint"] + sha256(scoring_path)).encode()).hexdigest()
    comparison = pd.read_csv(output / "model_comparison.csv")
    predictions = pd.read_parquet(output / "predictions.parquet")
    forecast = pd.read_parquet(output / "forecast.parquet")
    with psycopg.connect(database_url) as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS churn_runs (
            run_id TEXT PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            metrics JSONB NOT NULL, monitoring JSONB NOT NULL, forecast_info JSONB NOT NULL)""")
        connection.execute("""CREATE TABLE IF NOT EXISTS churn_model_scores (
            run_id TEXT REFERENCES churn_runs(run_id), model TEXT, validation_pr_auc DOUBLE PRECISION,
            roc_auc DOUBLE PRECISION, pr_auc DOUBLE PRECISION, f1 DOUBLE PRECISION,
            precision DOUBLE PRECISION, recall DOUBLE PRECISION, fit_seconds DOUBLE PRECISION,
            PRIMARY KEY (run_id, model))""")
        connection.execute("""CREATE TABLE IF NOT EXISTS churn_predictions (
            run_id TEXT REFERENCES churn_runs(run_id), subscriber_key TEXT, region_id INTEGER,
            as_of DATE, horizon_end DATE, split TEXT, probability DOUBLE PRECISION,
            actual INTEGER, risk_rank INTEGER, PRIMARY KEY (run_id, subscriber_key, as_of))""")
        connection.execute("""INSERT INTO churn_runs (run_id, metrics, monitoring, forecast_info)
            VALUES (%s, %s, %s, %s) ON CONFLICT (run_id) DO UPDATE SET
            metrics=EXCLUDED.metrics, monitoring=EXCLUDED.monitoring,
            forecast_info=EXCLUDED.forecast_info, created_at=now()""",
                           (run_id, Jsonb(metrics), Jsonb(monitor), Jsonb(forecast_info)))
        for table in ["churn_model_scores", "churn_predictions"]:
            connection.execute(f"DELETE FROM {table} WHERE run_id=%s", (run_id,))
        with connection.cursor() as cursor:
            cursor.executemany("INSERT INTO churn_model_scores VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                               [(run_id, r.model, r.validation_pr_auc, r.roc_auc, r.pr_auc, r.f1,
                                 r.precision, r.recall, r.fit_seconds) for r in comparison.itertuples()])
            with cursor.copy("COPY churn_predictions FROM STDIN") as copy:
                for r in predictions.itertuples():
                    copy.write_row((run_id, r.subscriber_key, int(r.region_id), r.as_of.date(),
                                    str(r.horizon_end_exclusive), r.split, float(r.churn_probability), int(r.churn_30d), None))
                for r in forecast.itertuples():
                    copy.write_row((run_id, r.subscriber_key, int(r.region_id), r.as_of.date(),
                                    str(r.horizon_end_exclusive), "forecast", float(r.churn_probability), None, int(r.risk_rank)))
        connection.execute("""CREATE OR REPLACE VIEW latest_churn_predictions AS
            SELECT * FROM churn_predictions WHERE run_id=(SELECT run_id FROM churn_runs ORDER BY created_at DESC LIMIT 1)""")
        connection.execute("""CREATE OR REPLACE VIEW latest_churn_models AS
            SELECT * FROM churn_model_scores WHERE run_id=(SELECT run_id FROM churn_runs ORDER BY created_at DESC LIMIT 1)""")
    return run_id


def publish_with_retry(output, database_url, scoring_path, attempts=3):
    for attempt in range(attempts):
        try:
            return publish_results(output, database_url, scoring_path)
        except psycopg.OperationalError:
            if attempt + 1 == attempts: raise
            logging.getLogger("churn").warning("Временная ошибка PostgreSQL, повтор %d", attempt + 1)
            time.sleep(2**attempt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = os.environ.get("OUTPUT_DIR", "/artifacts")
    config = os.environ.get("PIPELINE_CONFIG", "/app/config.json")
    features = os.environ.get("FEATURES_PATH", "/data/features.parquet")
    scoring = os.environ.get("SCORING_PATH", "/data/scoring_features.parquet")
    reports = os.environ.get("REPORTS_DIR", "/reports")
    run_pipeline(config, features, output, args.force, reports)
    predict(scoring, output, reports, config, features)
    if os.environ.get("DATABASE_URL"):
        run_id = publish_with_retry(output, os.environ["DATABASE_URL"], scoring)
        logging.getLogger("churn").info("PostgreSQL: сохранён расчёт %s", run_id)
