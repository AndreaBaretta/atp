from __future__ import annotations

from pathlib import Path

from atp.sources.lean_dojo_v2 import LeanDojoV2Source
from atp.sources.lean_workbook import LeanWorkbookSource


def test_source_resolve_versions(build_config) -> None:
    lean_source = LeanDojoV2Source()
    workbook_source = LeanWorkbookSource()
    lean_version = lean_source.resolve_version(build_config.sources[0])
    workbook_version = workbook_source.resolve_version(build_config.sources[1])
    assert lean_version.source_name == "lean_dojo_v2"
    assert workbook_version.source_name == "lean_workbook"


def test_source_download_and_normalize(build_config, tmp_path: Path) -> None:
    lean_source = LeanDojoV2Source()
    workbook_source = LeanWorkbookSource()
    paths = build_config.storage_paths(".")

    lean_download = lean_source.download(paths["raw_root"], build_config.sources[0])
    workbook_download = workbook_source.download(paths["raw_root"], build_config.sources[1])
    assert Path(lean_download.manifest_path).exists()
    assert Path(workbook_download.manifest_path).exists()

    lean_normalized = lean_source.normalize(lean_download, paths["normalized_root"], build_config.sources[0])
    workbook_normalized = workbook_source.normalize(workbook_download, paths["normalized_root"], build_config.sources[1])
    assert lean_normalized.theorem_records > 0
    assert workbook_normalized.theorem_records > 0
    assert Path(lean_normalized.theorem_path).exists()
    assert Path(workbook_normalized.theorem_path).exists()
