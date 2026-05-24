from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import orjson
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from atp.normalize import (
    ATTEMPT_COLUMNS,
    PROOF_STEP_COLUMNS,
    THEOREM_COLUMNS,
    CanonicalAttempt,
    CanonicalProofStep,
    CanonicalTheorem,
    dataframe_from_records,
    validate_records,
)


def ensure_dir(path: str | Path) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(8192)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def stable_json_dumps(payload: Any) -> bytes:
    return orjson.dumps(payload, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS)


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    target.write_bytes(stable_json_dumps(payload))
    return target


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def copy_path(source: str | Path, destination: str | Path) -> None:
    source_path = Path(source)
    destination_path = Path(destination)
    if source_path.is_dir():
        if destination_path.exists():
            shutil.rmtree(destination_path)
        shutil.copytree(source_path, destination_path)
    else:
        ensure_dir(destination_path.parent)
        shutil.copy2(source_path, destination_path)


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(orjson.dumps(record).decode("utf-8"))
            handle.write("\n")
    return target


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


class CanonicalWriter:
    """Columnar persistence for theorem-proving datasets.

    The output schema is intentionally stable and validation-heavy so later
    proving/search components can rely on it.
    """

    def write_theorems(self, records: list[dict[str, Any]], path: str | Path) -> Path:
        validated = validate_records(records, CanonicalTheorem)
        frame = dataframe_from_records(validated, THEOREM_COLUMNS)
        return self._write_dataframe(frame, path)

    def write_proof_steps(self, records: list[dict[str, Any]], path: str | Path) -> Path:
        validated = validate_records(records, CanonicalProofStep)
        frame = dataframe_from_records(validated, PROOF_STEP_COLUMNS)
        return self._write_dataframe(frame, path)

    def write_attempts(self, records: list[dict[str, Any]], path: str | Path) -> Path:
        validated = validate_records(records, CanonicalAttempt)
        frame = dataframe_from_records(validated, ATTEMPT_COLUMNS)
        return self._write_dataframe(frame, path)

    def _write_dataframe(self, frame: pd.DataFrame, path: str | Path) -> Path:
        target = Path(path)
        ensure_dir(target.parent)
        table = pa.Table.from_pandas(frame, preserve_index=False)
        pq.write_table(table, target)
        return target


def build_dataset_id(config_fingerprint: dict[str, Any]) -> str:
    return sha256_bytes(stable_json_dumps(config_fingerprint))[:16]


def build_fingerprint(config_payload: dict[str, Any]) -> dict[str, Any]:
    return config_payload


def initialize_manifest(dataset_build_id: str, config_payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_build_id": dataset_build_id,
        "created_at": datetime.now(UTC).isoformat(),
        "config": config_payload,
        "stages": {},
        "sources": {},
        "feature_metadata": {},
    }


def update_manifest(path: str | Path, updater: dict[str, Any]) -> dict[str, Any]:
    current = read_json(path) if Path(path).exists() else {}
    current.update(updater)
    write_json(path, current)
    return current


def build_duckdb_catalog(
    catalog_path: str | Path,
    theorems_path: str | Path,
    proof_steps_path: str | Path,
    attempts_path: str | Path,
    duplicates_path: str | Path,
) -> Path:
    catalog = Path(catalog_path)
    ensure_dir(catalog.parent)
    connection = duckdb.connect(str(catalog))
    connection.execute(f"CREATE OR REPLACE VIEW theorems AS SELECT * FROM read_parquet('{Path(theorems_path)}')")
    connection.execute(f"CREATE OR REPLACE VIEW proof_steps AS SELECT * FROM read_parquet('{Path(proof_steps_path)}')")
    connection.execute(f"CREATE OR REPLACE VIEW attempts AS SELECT * FROM read_parquet('{Path(attempts_path)}')")
    connection.execute(f"CREATE OR REPLACE VIEW duplicates AS SELECT * FROM read_parquet('{Path(duplicates_path)}')")
    connection.execute(
        """
        CREATE OR REPLACE VIEW theorem_summary AS
        SELECT
          source_name,
          split,
          COUNT(*) AS theorem_count,
          AVG(COALESCE(difficulty_total, difficulty_static, 0.0)) AS avg_difficulty
        FROM theorems
        GROUP BY source_name, split
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE VIEW difficulty_buckets AS
        SELECT
          theorem_id,
          source_name,
          CASE
            WHEN COALESCE(difficulty_total, difficulty_static, 0) < 0.33 THEN 'easy'
            WHEN COALESCE(difficulty_total, difficulty_static, 0) < 0.66 THEN 'medium'
            ELSE 'hard'
          END AS difficulty_bucket
        FROM theorems
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE VIEW source_counts AS
        SELECT source_name, COUNT(*) AS theorem_count
        FROM theorems
        GROUP BY source_name
        """
    )
    connection.close()
    return catalog


def catalog_query(catalog_path: str | Path, query: str) -> pd.DataFrame:
    connection = duckdb.connect(str(catalog_path), read_only=True)
    try:
        return connection.execute(query).df()
    finally:
        connection.close()
