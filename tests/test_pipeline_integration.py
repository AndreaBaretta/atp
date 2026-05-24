from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from atp.pipeline import build_context, stage_build, stage_download, stage_normalize
from atp.storage import read_json


@pytest.mark.integration
def test_lean_workbook_integration(build_config, tmp_path: Path) -> None:
    workbook_config = build_config.model_copy(deep=True)
    workbook_config.sources = [workbook_config.sources[1]]
    stage_build(workbook_config, ".")
    context = build_context(workbook_config, ".")
    theorems = pd.read_parquet(context["theorems_path"])
    assert len(theorems) >= 1
    assert "nl_statement" in theorems.columns


@pytest.mark.integration
def test_leandojo_v2_integration(build_config) -> None:
    lean_config = build_config.model_copy(deep=True)
    lean_config.sources = [lean_config.sources[0]]
    stage_build(lean_config, ".")
    context = build_context(lean_config, ".")
    proof_steps = pd.read_parquet(context["proof_steps_path"])
    theorems = pd.read_parquet(context["theorems_path"])
    assert len(theorems) >= 1
    assert len(proof_steps) >= 1
    assert theorems["proof_replayable"].notna().all()


@pytest.mark.integration
def test_end_to_end_build_is_deterministic(build_config) -> None:
    summary1 = stage_build(build_config, ".")
    context1 = build_context(build_config, ".")
    manifest1 = read_json(context1["manifest_path"])
    summary2 = stage_build(build_config, ".")
    context2 = build_context(build_config, ".")
    manifest2 = read_json(context2["manifest_path"])
    assert context1["dataset_build_id"] == context2["dataset_build_id"]
    assert manifest1["dataset_build_id"] == manifest2["dataset_build_id"]
    assert summary1["theorem_rows"] == summary2["theorem_rows"]
