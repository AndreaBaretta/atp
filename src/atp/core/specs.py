from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class TaskType(str, Enum):
    NEXT_TACTIC = "next_tactic"
    PROOF_SUFFIX = "proof_suffix"
    THEOREM_TO_PROOF = "theorem_to_proof"
    NL_TO_FORMAL = "nl_to_formal"
    NL_FORMAL_TO_PROOF = "nl_formal_to_proof"
    REPAIR = "repair"


class PromptTemplateSpec(BaseModel):
    include_nl_statement: bool = True
    include_formal_statement: bool = True
    include_local_context: bool = True
    include_retrieved_premises: bool = True
    include_proof_prefix: bool = True


class ModelSpec(BaseModel):
    family: str = "toy"
    name_or_path: str = "toy-gpt2"
    tokenizer_name_or_path: str | None = None
    pretrained_adapter_path: str | None = None
    max_length: int = 256
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    quantization: Literal["none", "4bit"] = "none"
    mutable_adapters: bool = True
    local_files_only: bool = False
    prompt_template: PromptTemplateSpec = Field(default_factory=PromptTemplateSpec)


class ViewConfig(BaseModel):
    output_root: str = "runs/train"
    dataset_dir: str | None = None
    dataset_build_id: str | None = None
    tasks: list[TaskType] = Field(
        default_factory=lambda: [
            TaskType.NEXT_TACTIC,
            TaskType.PROOF_SUFFIX,
            TaskType.THEOREM_TO_PROOF,
            TaskType.NL_TO_FORMAL,
            TaskType.NL_FORMAL_TO_PROOF,
        ]
    )
    max_examples_per_task: int | None = None
    proof_suffix_prefix_fraction: float = 0.5
    split_aliases: dict[str, str] = Field(
        default_factory=lambda: {
            "train": "train",
            "valid": "valid_in_distribution",
            "validation": "valid_in_distribution",
            "test": "test_hard",
        }
    )


class CurriculumConfig(BaseModel):
    schedule: Literal["static_easy_to_hard", "bucket_mixture", "adaptive_from_eval"] = "bucket_mixture"
    seed: int = 7
    num_buckets: int = 3
    task_mix: dict[TaskType, float] = Field(
        default_factory=lambda: {
            TaskType.NEXT_TACTIC: 0.45,
            TaskType.PROOF_SUFFIX: 0.25,
            TaskType.THEOREM_TO_PROOF: 0.15,
            TaskType.NL_TO_FORMAL: 0.10,
            TaskType.NL_FORMAL_TO_PROOF: 0.05,
        }
    )
    bucket_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "easy": 0.5,
            "medium": 0.3,
            "hard": 0.2,
        }
    )
    easy_fraction_start: float = 0.4
    easy_fraction_end: float = 1.0
    adaptive_from_eval_placeholder: bool = True

    @model_validator(mode="after")
    def validate_task_mix(self) -> "CurriculumConfig":
        total = sum(self.task_mix.values())
        if total <= 0:
            raise ValueError("task_mix must have positive weight mass")
        return self


class TrainerConfig(BaseModel):
    type: Literal["hf_qlora"] = "hf_qlora"
    output_root: str = "runs/train"
    run_name: str = "pretrain"
    adapter_method: Literal["lora", "qlora"] = "qlora"
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] = Field(default_factory=lambda: ["c_attn", "c_proj"])
    learning_rate: float = 5e-4
    weight_decay: float = 0.0
    batch_size: int = 2
    gradient_accumulation_steps: int = 1
    num_epochs: int = 1
    max_steps: int | None = None
    eval_every_steps: int = 10
    save_merged_model: bool = True
    train_split: str = "train"
    valid_split: str = "valid_in_distribution"
    seed: int = 7


class LoggingConfig(BaseModel):
    wandb_enabled: bool = False
    wandb_project: str = "atp"
    wandb_mode: Literal["online", "offline", "disabled"] = "disabled"
    console_metrics: bool = True


class EvaluationConfig(BaseModel):
    max_eval_examples: int | None = 32
    metrics: list[str] = Field(default_factory=lambda: ["loss"])


class SearchConfig(BaseModel):
    type: Literal["beam", "mcgs", "ttt_discover"] = "beam"
    beam_width: int = 4
    max_depth: int = 16
    max_expansions: int = 64
    top_k_actions: int = 4
    puct_c: float = 1.5
    loop_penalty: float = 0.05
    invalid_action_penalty: float = 0.2
    duplicate_state_pruning: bool = True


class TrajectoryConfig(BaseModel):
    output_root: str = "runs/prove"
    save_jsonl_blobs: bool = True
    export_root: str = "runs/trajectory_exports"


class RuntimeConfig(BaseModel):
    type: Literal["transformers", "vllm"] = "transformers"
    adapter_path: str | None = None
    max_new_tokens: int = 32
    top_k_actions: int = 4
    allow_mock: bool = False
    mock_responses: list[str] = Field(default_factory=list)


class ProofEnvConfig(BaseModel):
    type: Literal["lean_dojo"] = "lean_dojo"
    mode: Literal["dataset_replay", "native"] = "dataset_replay"
    invalid_action_penalty: float = 0.2
    step_reward: float = 0.1
    terminal_reward: float = 1.0


class AdaptationConfig(BaseModel):
    enabled: bool = False
    algorithm: Literal["policy_gradient_lora"] = "policy_gradient_lora"
    loss_type: Literal["reinforce", "entropic"] = "entropic"
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    update_every_n_expansions: int = 4
    update_after_k_rollouts: int = 0
    plateau_patience: int = 4
    max_updates_per_theorem: int = 8
    regularization_weight: float = 1e-4
    rollouts_per_step: int = 4
    archive_capacity: int = 128
    archive_children_per_expansion: int = 2
    reuse_exploration_c: float = 1.0
    entropic_kl_budget: float = 0.69314718056
    entropic_epsilon: float = 1e-6
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] = Field(default_factory=lambda: ["c_attn", "c_proj"])


class PretrainingExperimentConfig(BaseModel):
    project_name: str = "atp"
    run_name: str = "pretrain"
    dataset_dir: str | None = None
    dataset_build_id: str | None = None
    workspace_root: str = "."
    model: ModelSpec
    views: ViewConfig = Field(default_factory=ViewConfig)
    curriculum: CurriculumConfig = Field(default_factory=CurriculumConfig)
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    eval: EvaluationConfig = Field(default_factory=EvaluationConfig)

    def resolved_output_root(self) -> Path:
        return Path(self.trainer.output_root)


class InferenceExperimentConfig(BaseModel):
    project_name: str = "atp"
    run_name: str = "prove"
    dataset_dir: str | None = None
    dataset_build_id: str | None = None
    workspace_root: str = "."
    split: str = "test_hard"
    theorem_limit: int | None = None
    model: ModelSpec
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    proof_env: ProofEnvConfig = Field(default_factory=ProofEnvConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    adaptation: AdaptationConfig = Field(default_factory=AdaptationConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    trajectory: TrajectoryConfig = Field(default_factory=TrajectoryConfig)
