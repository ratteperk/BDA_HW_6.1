"""Подготовка признаков из исходного ZIP для хранения в DVC."""
import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import atomic_write, load_data


def prepare_data(archive, output, config_path):
    frame, profile = load_data(archive)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    columns = ["ts", "node_id", "failure"] + config["preprocessing"]["features"]
    table = pa.Table.from_pandas(frame[columns], preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"telemetry_profile"] = json.dumps(profile, sort_keys=True).encode()
    table = table.replace_schema_metadata(metadata)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(output, lambda path: pq.write_table(table, path, compression="snappy"))
    return profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default="../out.zip")
    parser.add_argument("--output", default="data/telemetry_features.parquet")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    args = parser.parse_args()
    print(json.dumps(prepare_data(args.archive, args.output, args.config), ensure_ascii=False, indent=2))
