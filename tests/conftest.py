from __future__ import annotations

from pathlib import Path

import pytest

from atp.config import BuildConfig, build_config_from_mapping


@pytest.fixture
def fixture_root() -> Path:
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def build_config(tmp_path: Path, fixture_root: Path) -> BuildConfig:
    config = build_config_from_mapping(
        {
            "project_name": "atp-test",
            "storage": {
                "raw_root": str(tmp_path / "raw"),
                "normalized_root": str(tmp_path / "normalized"),
                "derived_root": str(tmp_path / "derived"),
            },
            "clean": {"drop_missing_required": True, "collapse_whitespace": True},
            "split": {
                "train_fraction": 0.8,
                "valid_fraction": 0.1,
                "test_fraction": 0.1,
                "preserve_source_splits": True,
            },
            "annotate": {},
            "sources": [
                {
                    "name": "lean_dojo_mathlib",
                    "type": "lean_dojo_v2",
                    "enabled": True,
                    "extraction_mode": "dual",
                    "repo": "leanprover-community/mathlib4",
                    "repo_commit": "fixture-commit",
                    "lean_version": "v4.12.0",
                    "mathlib_commit": "fixture-commit",
                    "local_fixture_path": str(fixture_root / "lean_dojo_prebuilt"),
                },
                {
                    "name": "lean_workbook",
                    "type": "lean_workbook",
                    "enabled": True,
                    "revision": "fixture-rev",
                    "local_fixture_path": str(fixture_root / "lean_workbook_sample.jsonl"),
                    "source_splits": ["train"],
                },
            ],
        }
    )
    return config
