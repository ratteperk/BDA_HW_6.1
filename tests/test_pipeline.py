import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import psycopg

from pipeline import (FILES, QualityGateError, check_model_quality, load_data,
                      preprocess, run_pipeline, sha256)
from predict import predict
from prepare_data import NUMERIC_FEATURES, label_cohort, parse_dates
import run_stack


def save_frame(path, frame, profile):
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b'churn_profile'] = json.dumps(profile).encode()
    pq.write_table(table.replace_schema_metadata(metadata), path)


@pytest.fixture
def project(tmp_path):
    rng = np.random.default_rng(42)
    count = 1200
    label = (np.arange(count) % 5 == 0).astype(int)
    frame = pd.DataFrame({name: rng.uniform(0, 5, count) for name in NUMERIC_FEATURES})
    frame['quality_tickets'] = rng.poisson(1, count) + 5 * label
    frame['subscriber_key'] = [f'SUB{i:09}' for i in range(count)]
    frame['region_id'] = 1
    frame['churn_30d'] = label
    frame['as_of'] = pd.Timestamp('2025-11-30')
    profile = {'as_of': '2025-11-30', 'horizon_days': 30, 'horizon_end_exclusive': '2025-12-30',
               'lookback_days': 60, 'rows': count, 'positives': int(label.sum()),
               'prevalence': float(label.mean()), 'max_event_ts': '2025-11-29 12:00:00',
               'max_ingest_ts': '2025-11-29 13:00:00', 'max_ticket_ts': '2025-11-29 12:00:00',
               'excluded_early_churn': 10, 'cdr_files': 60, 'late_files': 2,
               'duplicate_cdr_rows': 2, 'removed_rows': 1}
    path = tmp_path / 'features.parquet'
    save_frame(path, frame, profile)
    config = json.loads((Path(__file__).parents[1] / 'config.json').read_text())
    config['data']['features_path'] = 'features.parquet'
    config['models']['hist_gradient_boosting']['max_iter'] = 20
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config))
    (tmp_path / 'prepare_data.py').write_text('test fixture')
    return config_path, path, frame, profile


def test_exact_30_day_label_and_exclusion_of_early_churn():
    subs = pd.DataFrame({'subscriber_key': list('abcde'), 'status': ['closed'] * 5})
    truth = pd.DataFrame({'subscriber_key': list('abcde'), 'churn_day_index': [-1, 59, 60, 89, 90]})
    result = label_cohort(subs, truth, pd.Timestamp('2025-10-01'), pd.Timestamp('2025-11-30'), 30)
    assert result.subscriber_key.tolist() == ['a', 'c', 'd', 'e']
    assert result.churn_30d.tolist() == [0, 1, 1, 0]
    assert not {'status', 'churn_day_index'} & set(result.columns)


def test_mixed_date_format():
    actual = parse_dates(pd.Series(['2025-10-02 12:00:00', '02.10.2025 12:00:00', 'broken']))
    assert actual.iloc[0] == actual.iloc[1] == pd.Timestamp('2025-10-02 12:00:00')
    assert pd.isna(actual.iloc[2])


def test_no_subscriber_overlap(project):
    config_path, _, frame, _ = project
    config = json.loads(config_path.read_text())
    splits = preprocess(frame, config['preprocessing'], config['quality'])
    keys = [set(frame.subscriber_key.iloc[s[2]]) for s in splits.values()]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])
    assert sum(map(len, keys)) == len(frame)
    assert not {'subscriber_key', 'churn_30d', 'status', 'retention_contact'} & set(splits['train'][0].columns)


@pytest.mark.parametrize('bad', ['future', 'duplicates', 'leakage', 'missing'])
def test_input_quality_gates_stop_pipeline(project, bad):
    config_path, path, frame, profile = project
    if bad == 'future': profile['max_ingest_ts'] = '2025-11-30 00:00:00'
    if bad == 'duplicates': frame.loc[1, 'subscriber_key'] = frame.loc[0, 'subscriber_key']
    if bad == 'leakage': frame['retention_contact'] = 1
    if bad == 'missing': frame = frame.drop(columns=NUMERIC_FEATURES[0])
    save_frame(path, frame, profile)
    with pytest.raises(QualityGateError): run_pipeline(config_path)
    assert not (config_path.parent / 'artifacts/manifest.json').exists()


def test_model_gate_rejects_bad_validation():
    with pytest.raises(QualityGateError):
        check_model_quality({'roc_auc': 0.5, 'pr_auc': 0.1}, 0.1,
                            {'min_validation_roc_auc': 0.55, 'min_pr_auc_over_prevalence': 1.1})


def test_saved_models_predictions_cache_and_rebuild(project):
    config_path, _, frame, profile = project
    first = run_pipeline(config_path)
    output = config_path.parent / 'artifacts'
    snapshot = {name: (sha256(output / name), (output / name).stat().st_mtime_ns) for name in FILES}
    assert run_pipeline(config_path) == first
    assert snapshot == {name: (sha256(output / name), (output / name).stat().st_mtime_ns) for name in FILES}
    model = joblib.load(output / 'model.joblib')
    assert model.predict_proba(frame[NUMERIC_FEATURES]).shape == (1200, 2)
    assert first['top100_test']['clients'] == 100
    table = pd.read_parquet(output / 'predictions.parquet')
    assert set(table.split) == {'train', 'validation', 'test'}
    assert table.subscriber_key.is_unique
    assert len(pd.read_csv(output / 'model_comparison.csv')) == 2
    (output / 'model.joblib').write_bytes(b'broken')
    assert run_pipeline(config_path) == first
    assert hasattr(joblib.load(output / 'model.joblib'), 'predict_proba')
    future = frame.drop(columns='churn_30d').copy()
    future['as_of'] = pd.Timestamp('2025-12-30')
    info = dict(profile, as_of='2025-12-30', horizon_end_exclusive='2026-01-29')
    scoring = config_path.parent / 'scoring.parquet'
    save_frame(scoring, future, info)
    result = predict(scoring, output, config_path.parent / 'reports', config_path, config_path.parent / 'features.parquet')
    assert result['clients'] == 1200 and result['labels_available'] is False
    assert 'churn_30d' not in pd.read_parquet(output / 'forecast.parquet')


def test_postgres_retries_only_temporary_error(monkeypatch, tmp_path):
    attempts = []
    def fake(*args):
        attempts.append(1)
        if len(attempts) < 3: raise psycopg.OperationalError('temporary')
        return 'run-id'
    monkeypatch.setattr(run_stack, 'publish_results', fake)
    monkeypatch.setattr(run_stack.time, 'sleep', lambda seconds: None)
    assert run_stack.publish_with_retry(tmp_path, 'unused', 'unused') == 'run-id'
    assert len(attempts) == 3
