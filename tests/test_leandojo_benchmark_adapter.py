from pathlib import Path

from atp.config import LeanDojoV2SourceConfig
from atp.sources.lean_dojo_v2 import LeanDojoV2Source
from atp.storage import read_jsonl


def test_leandojo_benchmark_directory_normalizes_to_jsonl(tmp_path: Path, fixture_root: Path) -> None:
    source = LeanDojoV2Source()
    config = LeanDojoV2SourceConfig(
        name="lean_dojo_mathlib",
        local_fixture_path=str(fixture_root / "lean_dojo_benchmark_format"),
        extraction_mode="prebuilt",
        repo="https://github.com/leanprover-community/mathlib",
        repo_commit="fixture-commit",
        mathlib_commit="fixture-commit",
        lean_version="Lean4",
        benchmark_split="random",
    )
    download = source.download(tmp_path / "raw", config)
    normalized = source.normalize(download, tmp_path / "normalized", config)
    theorem_rows = read_jsonl(normalized.theorem_path)
    proof_rows = read_jsonl(normalized.proof_steps_path)
    assert len(theorem_rows) == 1
    assert theorem_rows[0]["split"] == "train"
    assert len(proof_rows) == 2
