from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from atp.core.interfaces import TaskViewBuilder, TrainingExample, ViewManifest
from atp.core.specs import TaskType, ViewConfig
from atp.storage import ensure_dir, read_json, write_json, write_jsonl


def _stringify_list(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes, dict)):
        value = value.tolist()
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    return str(value)


class CanonicalTaskViewBuilder(TaskViewBuilder):
    def __init__(self, config: ViewConfig) -> None:
        self.config = config

    def build_all(self, dataset_dir: str, output_dir: str) -> list[ViewManifest]:
        dataset_root = Path(dataset_dir)
        theorems = pd.read_parquet(dataset_root / "theorems.parquet")
        proof_steps = pd.read_parquet(dataset_root / "proof_steps.parquet")
        output_root = ensure_dir(output_dir)
        manifests: list[ViewManifest] = []
        for task_type in self.config.tasks:
            examples = self._build_task(task_type, theorems, proof_steps)
            if self.config.max_examples_per_task is not None:
                examples = examples[: self.config.max_examples_per_task]
            target = output_root / f"{task_type.value}.jsonl"
            write_jsonl(target, [example.model_dump(mode="json") for example in examples])
            split_counts: dict[str, int] = {}
            for example in examples:
                split_counts[example.split] = split_counts.get(example.split, 0) + 1
            manifests.append(ViewManifest(task_type=task_type, path=str(target), count=len(examples), split_counts=split_counts))
        write_json(output_root / "manifest.json", {"views": [manifest.model_dump(mode="json") for manifest in manifests]})
        return manifests

    def _build_task(self, task_type: TaskType, theorems: pd.DataFrame, proof_steps: pd.DataFrame) -> list[TrainingExample]:
        if task_type is TaskType.NEXT_TACTIC:
            return self._build_next_tactic(theorems, proof_steps)
        if task_type is TaskType.PROOF_SUFFIX:
            return self._build_proof_suffix(theorems)
        if task_type is TaskType.THEOREM_TO_PROOF:
            return self._build_theorem_to_proof(theorems)
        if task_type is TaskType.NL_TO_FORMAL:
            return self._build_nl_to_formal(theorems)
        if task_type is TaskType.NL_FORMAL_TO_PROOF:
            return self._build_nl_formal_to_proof(theorems)
        raise KeyError(f"Unsupported task type: {task_type}")

    def _build_next_tactic(self, theorems: pd.DataFrame, proof_steps: pd.DataFrame) -> list[TrainingExample]:
        theorem_index = theorems.set_index("theorem_id", drop=False)
        examples: list[TrainingExample] = []
        for row in proof_steps.to_dict(orient="records"):
            theorem = theorem_index.loc[row["theorem_id"]]
            examples.append(
                TrainingExample(
                    example_id=f"{row['theorem_id']}:step:{row['step_idx']}",
                    theorem_id=row["theorem_id"],
                    task_type=TaskType.NEXT_TACTIC,
                    split=str(theorem.get("split") or "train"),
                    source_name=str(theorem.get("source_name")),
                    difficulty=float(theorem.get("difficulty_total")) if pd.notna(theorem.get("difficulty_total")) else None,
                    prompt_fields={
                        "formal_statement": theorem.get("formal_statement_canonical"),
                        "nl_statement": theorem.get("nl_statement"),
                        "goal": row.get("goal_before"),
                        "local_context": _stringify_list(row.get("local_context_before")),
                        "retrieved_premises": _stringify_list(row.get("retrieved_premises")),
                    },
                    target_text=str(row.get("tactic") or ""),
                    metadata={"step_idx": int(row.get("step_idx", 0))},
                )
            )
        return examples

    def _build_proof_suffix(self, theorems: pd.DataFrame) -> list[TrainingExample]:
        examples: list[TrainingExample] = []
        for row in theorems.to_dict(orient="records"):
            proof = row.get("proof_canonical")
            if not proof:
                continue
            tokens = str(proof).split()
            if len(tokens) < 2:
                continue
            pivot = max(1, int(len(tokens) * self.config.proof_suffix_prefix_fraction))
            prefix = " ".join(tokens[:pivot])
            suffix = " ".join(tokens[pivot:])
            if not suffix:
                continue
            examples.append(
                TrainingExample(
                    example_id=f"{row['theorem_id']}:proof_suffix",
                    theorem_id=row["theorem_id"],
                    task_type=TaskType.PROOF_SUFFIX,
                    split=str(row.get("split") or "train"),
                    source_name=str(row.get("source_name")),
                    difficulty=float(row.get("difficulty_total")) if pd.notna(row.get("difficulty_total")) else None,
                    prompt_fields={
                        "formal_statement": row.get("formal_statement_canonical"),
                        "nl_statement": row.get("nl_statement"),
                        "proof_prefix": prefix,
                    },
                    target_text=suffix,
                )
            )
        return examples

    def _build_theorem_to_proof(self, theorems: pd.DataFrame) -> list[TrainingExample]:
        examples: list[TrainingExample] = []
        for row in theorems.to_dict(orient="records"):
            proof = row.get("proof_canonical")
            if not proof:
                continue
            examples.append(
                TrainingExample(
                    example_id=f"{row['theorem_id']}:theorem_to_proof",
                    theorem_id=row["theorem_id"],
                    task_type=TaskType.THEOREM_TO_PROOF,
                    split=str(row.get("split") or "train"),
                    source_name=str(row.get("source_name")),
                    difficulty=float(row.get("difficulty_total")) if pd.notna(row.get("difficulty_total")) else None,
                    prompt_fields={
                        "formal_statement": row.get("formal_statement_canonical"),
                        "nl_statement": row.get("nl_statement"),
                    },
                    target_text=str(proof),
                )
            )
        return examples

    def _build_nl_to_formal(self, theorems: pd.DataFrame) -> list[TrainingExample]:
        examples: list[TrainingExample] = []
        for row in theorems.to_dict(orient="records"):
            if not row.get("nl_statement"):
                continue
            examples.append(
                TrainingExample(
                    example_id=f"{row['theorem_id']}:nl_to_formal",
                    theorem_id=row["theorem_id"],
                    task_type=TaskType.NL_TO_FORMAL,
                    split=str(row.get("split") or "train"),
                    source_name=str(row.get("source_name")),
                    difficulty=float(row.get("difficulty_total")) if pd.notna(row.get("difficulty_total")) else None,
                    prompt_fields={"nl_statement": row.get("nl_statement")},
                    target_text=str(row.get("formal_statement_canonical") or ""),
                )
            )
        return examples

    def _build_nl_formal_to_proof(self, theorems: pd.DataFrame) -> list[TrainingExample]:
        examples: list[TrainingExample] = []
        for row in theorems.to_dict(orient="records"):
            if not row.get("nl_statement") or not row.get("proof_canonical"):
                continue
            examples.append(
                TrainingExample(
                    example_id=f"{row['theorem_id']}:nl_formal_to_proof",
                    theorem_id=row["theorem_id"],
                    task_type=TaskType.NL_FORMAL_TO_PROOF,
                    split=str(row.get("split") or "train"),
                    source_name=str(row.get("source_name")),
                    difficulty=float(row.get("difficulty_total")) if pd.notna(row.get("difficulty_total")) else None,
                    prompt_fields={
                        "nl_statement": row.get("nl_statement"),
                        "formal_statement": row.get("formal_statement_canonical"),
                    },
                    target_text=str(row.get("proof_canonical")),
                )
            )
        return examples
