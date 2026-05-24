from __future__ import annotations

import json
from pathlib import Path

from atp.core.interfaces import TrainingExample
from atp.core.specs import PromptTemplateSpec, TaskType
from atp.storage import ensure_dir, write_json


class PromptFormatter:
    """Single prompt formatter shared by training and proving.

    The formatter uses explicit task labels rather than chat templates so the
    same structure can be consumed by HF training backends and later inference
    runtimes without hidden branching.
    """

    def __init__(self, template: PromptTemplateSpec) -> None:
        self.template = template

    def format_prompt(self, example: TrainingExample) -> str:
        parts = [f"Task: {example.task_type.value}"]
        fields = example.prompt_fields
        if self.template.include_nl_statement and fields.get("nl_statement"):
            parts.append(f"NL Statement:\n{fields['nl_statement']}")
        if self.template.include_formal_statement and fields.get("formal_statement"):
            parts.append(f"Formal Statement:\n{fields['formal_statement']}")
        if self.template.include_local_context and fields.get("local_context"):
            parts.append(f"Local Context:\n{fields['local_context']}")
        if fields.get("goal"):
            parts.append(f"Goal:\n{fields['goal']}")
        if self.template.include_retrieved_premises and fields.get("retrieved_premises"):
            parts.append(f"Retrieved Premises:\n{fields['retrieved_premises']}")
        if self.template.include_proof_prefix and fields.get("proof_prefix"):
            parts.append(f"Proof Prefix:\n{fields['proof_prefix']}")
        parts.append("Answer:")
        return "\n\n".join(parts)

    def format_pair(self, example: TrainingExample) -> tuple[str, str]:
        return self.format_prompt(example), example.target_text

    def save_metadata(self, path: str | Path) -> Path:
        target = Path(path)
        ensure_dir(target.parent)
        write_json(target, {"template": self.template.model_dump(mode="json")})
        return target
