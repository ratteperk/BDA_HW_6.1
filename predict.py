"""Прогноз для нового среза абонентов без использования будущих меток."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from pipeline import QualityGateError, atomic_write, psi, write_json
from prepare_data import sha256


def predict(features_path, artifacts, reports, config_path="config.json", reference_path="data/features.parquet"):
    artifacts, reports = Path(artifacts), Path(reports)
    config = json.loads(Path(config_path).read_text())
    table = pq.read_table(features_path)
    profile = json.loads(table.schema.metadata[b"churn_profile"])
    frame = table.to_pandas()
    columns = json.loads((artifacts / "features.json").read_text())
    as_of = pd.Timestamp(profile["as_of"])
    if pd.Timestamp(profile["horizon_end_exclusive"]) != as_of + pd.Timedelta(days=30):
        raise QualityGateError("Горизонт нового прогноза должен быть 30 дней")
    for key in ["max_event_ts", "max_ingest_ts", "max_ticket_ts"]:
        if profile.get(key) and pd.Timestamp(profile[key]) >= as_of:
            raise QualityGateError("В новом срезе есть данные после отсечки")
    if set(columns) - set(frame.columns) or frame.subscriber_key.duplicated().any():
        raise QualityGateError("Неверные признаки или повторяющиеся абоненты при прогнозе")
    if "churn_30d" in frame.columns:
        raise QualityGateError("Для нового прогноза используйте данные без будущих меток (--inference)")
    X = frame[columns].astype("float32")
    if np.isinf(X.to_numpy()).any() or (X < 0).any().any() or X.isna().mean().max() > config["quality"]["max_missing_fraction"]:
        raise QualityGateError("Недопустимые значения признаков при прогнозе")
    model = joblib.load(artifacts / "model.joblib")
    with threadpool_limits(limits=1):
        probability = model.predict_proba(X)[:, 1]
    result = frame[["subscriber_key", "region_id", "as_of"]].copy()
    result["churn_probability"] = probability
    result["horizon_end_exclusive"] = profile["horizon_end_exclusive"]
    result = result.sort_values(["churn_probability", "subscriber_key"], ascending=[False, True]).reset_index(drop=True)
    result["risk_rank"] = np.arange(1, len(result) + 1)
    atomic_write(artifacts / "forecast.parquet", lambda p: result.to_parquet(p, index=False))
    reports.mkdir(parents=True, exist_ok=True)
    atomic_write(reports / "top100_forecast.csv", lambda p: result.head(config["monitoring"]["top_clients"]).to_csv(p, index=False))
    regions = result.groupby("region_id").agg(clients=("subscriber_key", "size"), mean_risk=("churn_probability", "mean"))
    regions.to_csv(reports / "region_risk.csv")
    reference = pd.read_parquet(reference_path)
    drifts = {column: psi(reference[column].fillna(0), X[column].fillna(0)) for column in columns}
    info = {"as_of": profile["as_of"], "horizon_end_exclusive": profile["horizon_end_exclusive"],
            "clients": len(result), "mean_risk": float(probability.mean()), "labels_available": False,
            "psi": drifts, "alerts": [f"PSI {k} = {v:.3f}" for k, v in drifts.items() if v > config["monitoring"]["max_psi"]],
            "note": "Новый период и состав оставшихся клиентов; метрики качества пока посчитать нельзя"}
    write_json(artifacts / "forecast_manifest.json", {"features_sha256": sha256(features_path),
               "model_sha256": sha256(artifacts / "model.joblib"), "code_sha256": sha256(__file__),
               "as_of": profile["as_of"], "forecast_sha256": sha256(artifacts / "forecast.parquet")})
    write_json(artifacts / "forecast_info.json", info)
    write_json(reports / "forecast_info.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="data/scoring_features.parquet")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--reference", default="data/features.parquet")
    args = parser.parse_args()
    print(json.dumps(predict(args.features, args.artifacts, args.reports, args.config, args.reference), ensure_ascii=False, indent=2))
