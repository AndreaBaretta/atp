from pathlib import Path

from atp.core.specs import ViewConfig
from atp.storage import read_json
from atp.views.builder import CanonicalTaskViewBuilder


def test_task_view_builder_materializes_expected_views(tiny_dataset_dir: Path, tmp_path: Path) -> None:
    builder = CanonicalTaskViewBuilder(ViewConfig(output_root=str(tmp_path)))
    manifests = builder.build_all(str(tiny_dataset_dir), str(tmp_path / "views"))
    manifest = read_json(tmp_path / "views" / "manifest.json")
    assert len(manifests) == 5
    task_names = {payload["task_type"] for payload in manifest["views"]}
    assert task_names == {
        "next_tactic",
        "proof_suffix",
        "theorem_to_proof",
        "nl_to_formal",
        "nl_formal_to_proof",
    }
    next_tactic = next(item for item in manifests if item.task_type.value == "next_tactic")
    assert next_tactic.count == 2
