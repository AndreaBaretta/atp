import pandas as pd

from atp.clean import DeterministicSplitStrategy, canonicalize_theorems, deduplicate_theorems
from atp.config import SplitConfig


def test_duplicate_rows_collapse_by_identity() -> None:
    frame = pd.DataFrame(
        [
            {
                "theorem_id": "workbook:train:1",
                "source_name": "lean_workbook",
                "source_version": "v1",
                "formal_statement_raw": " theorem a : True := by trivial ",
                "formal_statement_canonical": "theorem a : True := by trivial",
                "proof_raw": "by trivial",
                "proof_canonical": "by trivial",
                "source_problem_id": "1",
            },
            {
                "theorem_id": "workbook:train:1-dup",
                "source_name": "lean_workbook",
                "source_version": "v1",
                "formal_statement_raw": "theorem a : True := by trivial",
                "formal_statement_canonical": "theorem a : True := by trivial",
                "proof_raw": "by trivial",
                "proof_canonical": "by trivial",
                "source_problem_id": "1",
            },
            {
                "theorem_id": "lean:c:f:d1",
                "source_name": "lean_dojo_v2",
                "source_version": "v1",
                "formal_statement_raw": "theorem a : True := by trivial",
                "formal_statement_canonical": "theorem a : True := by trivial",
                "proof_raw": "by trivial",
                "proof_canonical": "by trivial",
                "repo_commit": "c",
                "file_path": "f",
                "decl_name": "d1",
            },
            {
                "theorem_id": "lean:c:f:d2",
                "source_name": "lean_dojo_v2",
                "source_version": "v1",
                "formal_statement_raw": "theorem a : True := by trivial",
                "formal_statement_canonical": "theorem a : True := by trivial",
                "proof_raw": "by trivial",
                "proof_canonical": "by trivial",
                "repo_commit": "c",
                "file_path": "f",
                "decl_name": "d2",
            },
        ]
    )
    deduped, duplicates = deduplicate_theorems(canonicalize_theorems(frame))
    assert len(deduped) == 3
    assert len(duplicates) == 1


def test_split_assignment_is_deterministic() -> None:
    frame = pd.DataFrame(
        [
            {"theorem_id": "a", "source_name": "lean_dojo_v2", "repo_commit": "c", "namespace": "Mathlib.Algebra.Group", "file_path": "Mathlib/Algebra/Group.lean", "split": None},
            {"theorem_id": "b", "source_name": "lean_dojo_v2", "repo_commit": "c", "namespace": "Mathlib.Algebra.Group", "file_path": "Mathlib/Algebra/Group.lean", "split": None},
        ]
    )
    strategy = DeterministicSplitStrategy()
    config = SplitConfig(train_fraction=0.8, valid_fraction=0.1, test_fraction=0.1, preserve_source_splits=True)
    assigned1 = strategy.assign_splits(frame, config)
    assigned2 = strategy.assign_splits(frame, config)
    assert assigned1["split"].tolist() == assigned2["split"].tolist()
    assert len(set(assigned1["split"].tolist())) == 1
