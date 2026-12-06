import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
import pytest

from pipeline import FILES, digest, load_data, preprocess, run_pipeline, workload
from prepare_data import prepare_data


@pytest.fixture
def project(tmp_path):
    rng = np.random.default_rng(42)
    archive_path = tmp_path / 'out.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        for day in range(1, 7):
            failure = np.arange(200) % 10 == 0
            frame = pd.DataFrame({
                'ts': [f'2025-12-{day:02}T12:00:00'] * 200,
                'node_id': ['N1'] * 200,
                'level': np.where(failure, 'ERROR', 'INFO'),
                'message': np.where(failure, 'failure', 'normal'),
                'load_pct': rng.uniform(0, 100, 200),
                'active_sessions': rng.integers(0, 100, 200),
                'error_rate': np.where(failure, 0.2, 0.001),
                'latency_ms': np.where(failure, 100., 10.),
                'temperature_c': rng.normal(38, 2, 200),
            })
            layer = 'late_delivery' if day == 6 else 'raw'
            archive.writestr(f'out/{layer}/telemetry/dt=2025-12-{day:02}/telemetry.jsonl',
                             frame.to_json(orient='records', lines=True))
        archive.writestr('out/raw/dictionaries/nodes_snapshot_2025-12-01.csv', 'node_id\nN1\n')
    config = json.loads((Path(__file__).parents[1] / 'config.json').read_text())
    config['data']['archive_path'] = 'data/features.parquet'
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config))
    features_path = tmp_path / 'data/features.parquet'
    prepare_data(archive_path, features_path, config_path)
    return config_path, features_path, tmp_path / 'artifacts'


def test_preparation_excludes_leaks_and_includes_late_delivery(project):
    config_path, path, _ = project
    frame, profile = load_data(path)
    assert len(frame) == 1200 and profile['late_files'] == 1
    assert not {'level', 'message'} & set(frame.columns)
    splits = preprocess(frame, json.loads(config_path.read_text())['preprocessing'])
    indices = [set(value[2]) for value in splits.values()]
    assert not (indices[0] & indices[1] or indices[0] & indices[2] or indices[1] & indices[2])
    assert sum(map(len, indices)) == len(frame)


def test_model_roundtrip_and_cache(project):
    config_path, features_path, output = project
    first = run_pipeline(config_path)
    files = {name: (digest(output / name), (output / name).stat().st_mtime_ns) for name in FILES}
    assert run_pipeline(config_path) == first
    assert files == {name: (digest(output / name), (output / name).stat().st_mtime_ns) for name in FILES}
    assert 'CACHE HIT' in (output / 'pipeline.log').read_text()
    model = joblib.load(output / 'model.joblib')
    frame, _ = load_data(features_path)
    config = json.loads(config_path.read_text())
    splits = preprocess(frame, config['preprocessing'])
    X_train = splits['train'][0]
    expected_mean = model[0].transform(X_train).mean(axis=0)
    np.testing.assert_allclose(model[1].mean_, expected_mean, rtol=1e-5)
    assert model.predict_proba(splits['test'][0]).shape == (240, 2)
    assert run_pipeline(config_path, force=True) == first


def test_corruption_and_config_change_invalidate_cache(project):
    config_path, _, output = project
    first = run_pipeline(config_path)
    (output / 'model.joblib').write_bytes(b'broken')
    assert run_pipeline(config_path) == first
    assert hasattr(joblib.load(output / 'model.joblib'), 'predict_proba')
    original_id = json.loads((output / 'manifest.json').read_text())['fingerprint']
    config = json.loads(config_path.read_text())
    config['model']['C'] = 0.5
    config_path.write_text(json.dumps(config))
    run_pipeline(config_path)
    assert original_id != json.loads((output / 'manifest.json').read_text())['fingerprint']


def test_missing_input_logs_error(project):
    config_path, path, output = project
    with pytest.raises(FileNotFoundError):
        run_pipeline(config_path, data_path=path.parent / 'missing.parquet')
    assert 'ERROR' in (output / 'pipeline.log').read_text()
    assert not (output / 'manifest.json').exists()


def test_leakage_feature_is_rejected(project):
    config_path, _, _ = project
    config = json.loads(config_path.read_text())
    config['preprocessing']['features'].append('message')
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='список признаков'):
        run_pipeline(config_path)


def test_workload_counts_all_alerts_and_peak(project):
    config_path, path, _ = project
    frame, profile = load_data(path)
    sample = np.concatenate([np.arange(start, start + 20) for start in range(0, 1200, 200)])
    labels = frame.failure.iloc[sample]
    config = json.loads(config_path.read_text())['monitoring']
    daily = workload(frame, sample, labels, labels.to_numpy(), profile['source_nodes'], config)
    np.testing.assert_allclose(daily.alerts, 900000.)
    assert (daily.false_alerts == 0).all()
    assert not daily.within_daily_budget.any()
