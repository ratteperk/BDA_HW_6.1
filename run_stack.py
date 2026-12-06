"""Запуск модели и сохранение результатов в PostgreSQL для Grafana."""
import argparse
import json
import logging
import os
from pathlib import Path

import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

from pipeline import run_pipeline


def publish_results(output, database_url):
    output = Path(output)
    metrics = json.loads((output / "metrics.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    run_id = manifest["fingerprint"]
    daily = pd.read_csv(output / "workload.csv")
    with psycopg.connect(database_url) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS model_runs (
                run_id TEXT PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                metrics JSONB NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS daily_workload (
                run_id TEXT REFERENCES model_runs(run_id), day DATE,
                alerts DOUBLE PRECISION NOT NULL, false_alerts DOUBLE PRECISION NOT NULL,
                missed DOUBLE PRECISION NOT NULL, PRIMARY KEY (run_id, day)
            )
        """)
        connection.execute("""
            INSERT INTO model_runs (run_id, metrics) VALUES (%s, %s)
            ON CONFLICT (run_id) DO UPDATE SET metrics = EXCLUDED.metrics, created_at = now()
        """, (run_id, Jsonb(metrics)))
        connection.execute("DELETE FROM daily_workload WHERE run_id = %s", (run_id,))
        with connection.cursor() as cursor:
            cursor.executemany("""
                INSERT INTO daily_workload (run_id, day, alerts, false_alerts, missed)
                VALUES (%s, %s, %s, %s, %s)
            """, [(run_id, row.day, float(row.alerts), float(row.false_alerts), float(row.missed))
                  for row in daily.itertuples(index=False)])
        connection.execute("""
            CREATE OR REPLACE VIEW latest_workload AS
            SELECT day, alerts, false_alerts, missed FROM daily_workload
            WHERE run_id = (SELECT run_id FROM model_runs ORDER BY created_at DESC LIMIT 1)
        """)
    logging.getLogger("telemetry").info("PostgreSQL: результаты сохранены, run_id=%s", run_id)
    return run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = os.environ.get("OUTPUT_DIR", "/artifacts")
    run_pipeline(os.environ.get("PIPELINE_CONFIG", "/app/config.json"),
                 data_path=os.environ.get("FEATURES_PATH", "/data/features.parquet"),
                 output_path=output, force=args.force)
    database_url = os.environ.get("DATABASE_URL")
    if database_url:
        publish_results(output, database_url)
