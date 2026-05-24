import pandas as pd

from atp.annotate import CurriculumAnnotator
from atp.config import AnnotateConfig


def test_annotation_populates_features_with_nullable_nl() -> None:
    theorems = pd.DataFrame(
        [
            {
                "theorem_id": "lean:1",
                "source_name": "lean_dojo_v2",
                "source_version": "v1",
                "formal_statement_canonical": "theorem logic_id (P : Prop) : P -> P := by intro h; exact h",
                "proof_canonical": "by intro h; exact h",
                "imports": ["Mathlib.Logic.Basic"],
                "namespace": "Mathlib.Logic.Basic",
                "has_proof": True,
                "proof_replayable": True,
                "nl_statement": None,
            },
            {
                "theorem_id": "workbook:1",
                "source_name": "lean_workbook",
                "source_version": "v1",
                "formal_statement_canonical": "theorem wb1 (n : Nat) : n = n := by rfl",
                "proof_canonical": "by rfl",
                "imports": [],
                "namespace": "LeanWorkbook",
                "has_proof": True,
                "proof_replayable": None,
                "nl_statement": "For all natural numbers n, n equals n.",
            },
        ]
    )
    proof_steps = pd.DataFrame(
        [
            {
                "step_id": "s1",
                "theorem_id": "lean:1",
                "step_idx": 0,
                "goal_before": "P ⊢ P",
                "local_context_before": ["h : P"],
                "tactic": "intro h",
                "goal_after": "⊢ P",
                "used_premises": [],
                "retrieved_premises": ["logic_id"],
                "is_success": True,
            },
            {
                "step_id": "s2",
                "theorem_id": "workbook:1",
                "step_idx": 0,
                "goal_before": "⊢ n = n",
                "local_context_before": ["n : Nat"],
                "tactic": "rfl",
                "goal_after": "",
                "used_premises": [],
                "retrieved_premises": [],
                "is_success": True,
            },
        ]
    )
    annotator = CurriculumAnnotator()
    annotated_steps = annotator.annotate_steps(theorems, proof_steps, AnnotateConfig())
    annotated_theorems = annotator.annotate_theorems(theorems, annotated_steps, AnnotateConfig())
    assert annotated_theorems["difficulty_total"].equals(annotated_theorems["difficulty_static"])
    assert annotated_theorems["nl_formal_gap_score"].isna().sum() == 1
    assert annotated_steps["tactic_rarity"].notna().all()
