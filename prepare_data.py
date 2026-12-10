"""Подготовка признаков и метки оттока на следующие 30 дней."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

NUMERIC_FEATURES = ["events_previous_30", "events_recent_30", "activity_ratio",
                    "active_days", "days_since_last_event", "bytes_recent_30",
                    "duration_recent_30", "charge_recent_30", "tickets_total",
                    "tickets_recent_15", "quality_tickets", "phone_tickets",
                    "tenure_days", "segment_premium", "segment_b2b_small", "segment_b2b_large"]
FORBIDDEN = {"status", "retention_contact", "churn_day_index", "churned", "churn_30d",
             "subscriber_key", "actual_churn_date", "closed_ts", "text", "resolution_code"}


def sha256(path):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def parse_dates(series):
    result = pd.to_datetime(series, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    missing = result.isna()
    result.loc[missing] = pd.to_datetime(series.loc[missing], format="%d.%m.%Y %H:%M:%S", errors="coerce")
    return result


def label_cohort(subscribers, truth, start, as_of, horizon_days):
    if truth.subscriber_key.duplicated().any() or subscribers.subscriber_key.duplicated().any():
        raise ValueError("Повторяющиеся subscriber_key в справочнике или метках")
    frame = subscribers.drop(columns=["status"], errors="ignore").merge(
        truth[["subscriber_key", "churn_day_index"]], on="subscriber_key", how="left", validate="one_to_one")
    if frame.churn_day_index.isna().any():
        raise ValueError("Для части абонентов нет истинной метки")
    offset = (as_of - start).days
    days = frame.churn_day_index
    frame = frame[(days < 0) | (days >= offset)].copy()
    frame["churn_30d"] = frame.churn_day_index.between(offset, offset + horizon_days - 1).astype("int8")
    return frame.drop(columns="churn_day_index").reset_index(drop=True)


def prepare_data(archive_path, truth_path, output, config_path, as_of_override=None, inference=False):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))["data"]
    as_of = pd.Timestamp(as_of_override or config["as_of"])
    horizon = int(config["horizon_days"])
    lookback = int(config["lookback_days"])
    if horizon != 30 or lookback != 60:
        raise ValueError("В этой работе горизонт 30 суток, окно признаков 60 суток")
    profile = {"as_of": str(as_of.date()), "horizon_end_exclusive": str((as_of + pd.Timedelta(days=horizon)).date()),
               "horizon_days": horizon, "lookback_days": lookback, "mode": "scoring" if inference else "training", "source_archive_sha256": sha256(archive_path),
               "truth_sha256": sha256(truth_path), "source_rows": 0, "removed_rows": 0,
               "duplicate_cdr_rows": 0, "late_files": 0, "cdr_files": 0, "ticket_files": 0,
               "max_event_ts": None, "max_ingest_ts": None, "skipped_files": []}
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        cdr_names = sorted(n for n in names if re.match(r"out/(raw|late_delivery)/cdr/dt=.+/cdr.csv$", n))
        dates = sorted(pd.Timestamp(re.search(r"dt=([^/]+)", n).group(1)) for n in cdr_names)
        start = dates[0]
        if not inference and as_of + pd.Timedelta(days=horizon) > dates[-1] + pd.Timedelta(days=1):
            raise ValueError("В архиве не покрыт полный будущий горизонт")
        if as_of > dates[-1] + pd.Timedelta(days=1):
            raise ValueError("Отсечка позже доступной истории")
        if as_of - pd.Timedelta(days=lookback) < start:
            raise ValueError("Недостаточно истории до отсечки")
        with archive.open(f"out/raw/dictionaries/subscribers_snapshot_{start.date()}.csv") as stream:
            subscribers = pd.read_csv(stream)
        truth = pd.read_csv(truth_path)
        frame = label_cohort(subscribers, truth, start, as_of, horizon)
        keys = pd.Index(frame.subscriber_key)
        size = len(frame)
        values = {name: np.zeros(size, dtype="float64") for name in NUMERIC_FEATURES}
        last_seen = np.full(size, (as_of - pd.Timedelta(days=lookback + 1)).value, dtype="int64")
        window_start = as_of - pd.Timedelta(days=lookback)
        recent_start = as_of - pd.Timedelta(days=30)
        for name in cdr_names:
            day = pd.Timestamp(re.search(r"dt=([^/]+)", name).group(1))
            if not window_start <= day < as_of:
                continue
            columns = ["record_id", "event_ts", "ingest_ts", "subscriber_key", "bytes_down", "duration_sec", "charge"]
            with archive.open(name) as stream:
                part = pd.read_csv(stream, usecols=columns, encoding_errors="replace", on_bad_lines="skip", low_memory=False)
            profile["source_rows"] += len(part)
            part["event_ts"] = parse_dates(part.event_ts)
            part["ingest_ts"] = parse_dates(part.ingest_ts)
            for col in ["bytes_down", "duration_sec", "charge"]:
                part[col] = pd.to_numeric(part[col], errors="coerce")
            valid = part.subscriber_key.astype(str).str.match(r"^SUB\d+$") & part.record_id.notna()
            valid &= part.event_ts.ge(window_start) & part.event_ts.lt(as_of) & part.ingest_ts.lt(as_of)
            valid &= part[["bytes_down", "duration_sec", "charge"]].notna().all(axis=1)
            profile["removed_rows"] += int((~valid).sum())
            part = part.loc[valid].copy()
            duplicates = part.record_id.duplicated()
            profile["duplicate_cdr_rows"] += int(duplicates.sum())
            part = part.loc[~duplicates]
            for field in ["event_ts", "ingest_ts"]:
                maximum = str(part[field].max())
                key = "max_" + field
                if len(part): profile[key] = max(profile[key] or maximum, maximum)
            index = keys.get_indexer(part.subscriber_key)
            keep = index >= 0
            part = part.loc[keep].copy()
            index = index[keep]
            recent = part.event_ts.ge(recent_start).to_numpy()
            values["events_recent_30"] += np.bincount(index[recent], minlength=size)
            values["events_previous_30"] += np.bincount(index[~recent], minlength=size)
            values["active_days"][np.unique(index)] += 1
            for source, target, upper in [("bytes_down", "bytes_recent_30", 10**10),
                                          ("duration_sec", "duration_recent_30", 86400),
                                          ("charge", "charge_recent_30", 100000)]:
                cleaned = part[source].clip(0, upper).to_numpy()
                values[target] += np.bincount(index[recent], weights=cleaned[recent], minlength=size)
            np.maximum.at(last_seen, index, part.event_ts.astype("int64").to_numpy())
            profile["cdr_files"] += 1
            profile["late_files"] += int("late_delivery" in name)
        ticket_names = sorted(n for n in names if re.match(r"out/(raw|late_delivery)/tickets/dt=.+/tickets.csv$", n))
        tickets = []
        for name in ticket_names:
            day = pd.Timestamp(re.search(r"dt=([^/]+)", name).group(1))
            if not window_start <= day < as_of: continue
            with archive.open(name) as stream:
                part = pd.read_csv(stream, usecols=["ticket_id", "created_ts", "subscriber_key", "category", "channel"])
            part["created_ts"] = parse_dates(part.created_ts)
            tickets.append(part[part.created_ts.ge(window_start) & part.created_ts.lt(as_of)])
            profile["ticket_files"] += 1
        if tickets:
            tickets = pd.concat(tickets, ignore_index=True).drop_duplicates("ticket_id")
            tickets["category"] = tickets.category.astype(str).str.strip().str.lower()
            tickets["channel"] = tickets.channel.astype(str).str.strip().str.lower()
            index = keys.get_indexer(tickets.subscriber_key)
            keep = index >= 0
            tickets, index = tickets.loc[keep], index[keep]
            values["tickets_total"] = np.bincount(index, minlength=size)
            for target, mask in [("tickets_recent_15", tickets.created_ts.ge(as_of - pd.Timedelta(days=15))),
                                 ("quality_tickets", tickets.category.eq("quality")),
                                 ("phone_tickets", tickets.channel.eq("phone"))]:
                values[target] = np.bincount(index[mask.to_numpy()], minlength=size)
            profile["max_ticket_ts"] = str(tickets.created_ts.max())
    values["days_since_last_event"] = (as_of.value - last_seen) / (86400 * 10**9)
    values["activity_ratio"] = (values["events_recent_30"] + 1) / (values["events_previous_30"] + 1)
    values["tenure_days"] = (as_of - pd.to_datetime(frame.activated_at)).dt.days.to_numpy()
    for segment in ["premium", "b2b_small", "b2b_large"]:
        values["segment_" + segment] = frame.segment.eq(segment).astype(float).to_numpy()
    for name in NUMERIC_FEATURES:
        frame[name] = values[name].astype("float32")
    frame = frame[["subscriber_key", "region_id", "churn_30d"] + NUMERIC_FEATURES]
    frame["as_of"] = as_of
    profile.update(rows=len(frame), positives=int(frame.churn_30d.sum()), prevalence=float(frame.churn_30d.mean()),
                   excluded_early_churn=len(subscribers) - len(frame), features=NUMERIC_FEATURES)
    if profile["removed_rows"] / max(1, profile["source_rows"]) > config["max_removed_fraction"]:
        raise ValueError("Quality gate: слишком много повреждённых или недоступных к отсечке CDR")
    if inference:
        frame = frame.drop(columns="churn_30d")
        profile["positives"] = None
        profile["prevalence"] = None
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"churn_profile"] = json.dumps(profile, sort_keys=True).encode()
    temporary = output.with_suffix(".tmp.parquet")
    pq.write_table(table.replace_schema_metadata(metadata), temporary, compression="snappy")
    temporary.replace(output)
    return profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default="../out.zip")
    parser.add_argument("--truth", default="../churn_truth.csv")
    parser.add_argument("--output", default="data/features.parquet")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--as-of")
    parser.add_argument("--inference", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare_data(args.archive, args.truth, args.output, args.config, args.as_of, args.inference), ensure_ascii=False, indent=2))
