from pathlib import Path

import pandas as pd

from atp.storage import CanonicalWriter, build_duckdb_catalog, catalog_query


def test_duckdb_catalog_views(tmp_path: Path) -> None:
    writer = CanonicalWriter()
    theorems = [
        {
            "theorem_id": "t1",
            "source_name": "lean_workbook",
            "source_version": "v1",
            "split": "train",
            "repo": None,
            "repo_commit": None,
            "lean_version": None,
            "mathlib_commit": None,
            "file_path": None,
            "namespace": "LeanWorkbook",
            "decl_name": "t1",
            "formal_statement_raw": "theorem t1 : True := by trivial",
            "formal_statement_canonical": "theorem t1 : True := by trivial",
            "proof_raw": "by trivial",
            "proof_canonical": "by trivial",
            "imports": [],
            "has_proof": True,
            "difficulty_static": 0.2,
            "difficulty_total": 0.2,
        }
    ]
    proof_steps = []
    attempts = []
    duplicates = []
    theorem_path = writer.write_theorems(theorems, tmp_path / "theorems.parquet")
    proof_step_path = writer.write_proof_steps(proof_steps, tmp_path / "proof_steps.parquet")
    attempts_path = writer.write_attempts(attempts, tmp_path / "attempts.parquet")
    duplicates_path = writer.write_theorems(duplicates, tmp_path / "duplicates.parquet")
    catalog_path = build_duckdb_catalog(tmp_path / "catalog.duckdb", theorem_path, proof_step_path, attempts_path, duplicates_path)
    result = catalog_query(catalog_path, "SELECT theorem_count FROM source_counts")
    assert result.iloc[0]["theorem_count"] == 1
