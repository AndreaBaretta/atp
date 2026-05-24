from __future__ import annotations

from pathlib import Path

import pytest

from atp.config import BuildConfig, build_config_from_mapping
from atp.core.specs import InferenceExperimentConfig, PretrainingExperimentConfig
from atp.storage import CanonicalWriter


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


@pytest.fixture
def tiny_dataset_dir(tmp_path: Path) -> Path:
    dataset_dir = tmp_path / "dataset_build"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    writer = CanonicalWriter()
    theorems = [
        {
            "theorem_id": "lean:logic_id",
            "source_name": "lean_dojo_v2",
            "source_version": "fixture",
            "split": "train",
            "repo": "lean",
            "repo_commit": "fixture",
            "lean_version": "Lean4",
            "mathlib_commit": "fixture",
            "file_path": "Mathlib/Logic/Basic.lean",
            "namespace": "Mathlib.Logic.Basic",
            "decl_name": "logic_id",
            "formal_statement_raw": "theorem logic_id (P : Prop) : P -> P := by intro h; exact h",
            "formal_statement_canonical": "theorem logic_id (P : Prop) : P -> P := by intro h; exact h",
            "proof_raw": "by intro h exact h",
            "proof_canonical": "by intro h exact h",
            "imports": ["Mathlib.Logic.Basic"],
            "has_proof": True,
            "difficulty_total": 0.2,
        },
        {
            "theorem_id": "workbook:1",
            "source_name": "lean_workbook",
            "source_version": "fixture",
            "split": "valid_in_distribution",
            "repo": None,
            "repo_commit": None,
            "lean_version": None,
            "mathlib_commit": None,
            "file_path": None,
            "namespace": "LeanWorkbook",
            "decl_name": "wb1",
            "formal_statement_raw": "theorem wb1 (n : Nat) : n = n := by rfl",
            "formal_statement_canonical": "theorem wb1 (n : Nat) : n = n := by rfl",
            "proof_raw": "by rfl",
            "proof_canonical": "by rfl",
            "imports": [],
            "has_proof": True,
            "nl_statement": "For all natural numbers n, n equals n.",
            "difficulty_total": 0.4,
        },
    ]
    proof_steps = [
        {
            "step_id": "logic-step-0",
            "theorem_id": "lean:logic_id",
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
            "step_id": "logic-step-1",
            "theorem_id": "lean:logic_id",
            "step_idx": 1,
            "goal_before": "⊢ P",
            "local_context_before": ["h : P"],
            "tactic": "exact h",
            "goal_after": "",
            "used_premises": [],
            "retrieved_premises": ["logic_id"],
            "is_success": True,
        },
    ]
    writer.write_theorems(theorems, dataset_dir / "theorems.parquet")
    writer.write_proof_steps(proof_steps, dataset_dir / "proof_steps.parquet")
    writer.write_attempts([], dataset_dir / "attempts.parquet")
    return dataset_dir


@pytest.fixture
def tiny_pretrain_experiment(tmp_path: Path, tiny_dataset_dir: Path) -> PretrainingExperimentConfig:
    return PretrainingExperimentConfig.model_validate(
        {
            "project_name": "atp-test",
            "run_name": "toy_hf_pretrain_smoke",
            "dataset_dir": str(tiny_dataset_dir),
            "workspace_root": ".",
            "model": {
                "family": "toy",
                "name_or_path": "toy-gpt2",
                "max_length": 128,
                "dtype": "float32",
                "quantization": "none",
                "mutable_adapters": True,
                "local_files_only": True,
            },
            "views": {
                "output_root": str(tmp_path / "runs" / "train"),
                "dataset_dir": str(tiny_dataset_dir),
            },
            "curriculum": {
                "schedule": "bucket_mixture",
                "seed": 11,
                "num_buckets": 3,
                "task_mix": {
                    "next_tactic": 0.5,
                    "proof_suffix": 0.2,
                    "theorem_to_proof": 0.1,
                    "nl_to_formal": 0.1,
                    "nl_formal_to_proof": 0.1,
                },
            },
            "trainer": {
                "type": "hf_qlora",
                "output_root": str(tmp_path / "runs" / "train"),
                "run_name": "toy_hf_pretrain_smoke",
                "adapter_method": "lora",
                "batch_size": 1,
                "gradient_accumulation_steps": 1,
                "num_epochs": 1,
                "learning_rate": 0.001,
                "target_modules": ["c_attn", "c_proj"],
                "save_merged_model": True,
                "train_split": "train",
                "valid_split": "valid_in_distribution",
                "seed": 17,
            },
            "logging": {
                "wandb_enabled": False,
                "wandb_mode": "disabled",
            },
            "eval": {
                "max_eval_examples": 8,
                "metrics": ["loss"],
            },
        }
    )


@pytest.fixture
def tiny_inference_experiment(tmp_path: Path, tiny_dataset_dir: Path) -> InferenceExperimentConfig:
    return InferenceExperimentConfig.model_validate(
        {
            "project_name": "atp-test",
            "run_name": "toy_beam_eval",
            "dataset_dir": str(tiny_dataset_dir),
            "workspace_root": ".",
            "split": "train",
            "theorem_limit": 1,
            "model": {
                "family": "toy",
                "name_or_path": "toy-gpt2",
                "max_length": 128,
                "dtype": "float32",
                "quantization": "none",
                "mutable_adapters": True,
                "local_files_only": True,
            },
            "runtime": {
                "type": "transformers",
                "allow_mock": True,
                "mock_responses": ["intro h", "exact h"],
                "max_new_tokens": 16,
                "top_k_actions": 1,
            },
            "proof_env": {
                "type": "lean_dojo",
                "mode": "dataset_replay",
                "invalid_action_penalty": 0.2,
                "step_reward": 0.1,
                "terminal_reward": 1.0,
            },
            "search": {
                "type": "beam",
                "beam_width": 2,
                "max_depth": 4,
                "max_expansions": 8,
                "top_k_actions": 1,
                "duplicate_state_pruning": True,
            },
            "adaptation": {
                "enabled": False,
                "algorithm": "policy_gradient_lora",
                "loss_type": "reinforce",
                "update_every_n_expansions": 2,
                "plateau_patience": 2,
            },
            "logging": {
                "wandb_enabled": False,
                "wandb_mode": "disabled",
            },
            "trajectory": {
                "output_root": str(tmp_path / "runs" / "prove"),
                "save_jsonl_blobs": True,
                "export_root": str(tmp_path / "runs" / "trajectory_exports"),
            },
        }
    )


@pytest.fixture
def tiny_mcgs_experiment(tiny_inference_experiment: InferenceExperimentConfig) -> InferenceExperimentConfig:
    experiment = tiny_inference_experiment.model_copy(deep=True)
    experiment.run_name = "toy_mcgs_eval"
    experiment.search.type = "mcgs"
    return experiment


@pytest.fixture
def tiny_online_rl_experiment(tiny_inference_experiment: InferenceExperimentConfig) -> InferenceExperimentConfig:
    experiment = tiny_inference_experiment.model_copy(deep=True)
    experiment.run_name = "toy_online_rl"
    experiment.search.type = "mcgs"
    experiment.adaptation.enabled = True
    experiment.adaptation.loss_type = "entropic"
    experiment.adaptation.update_every_n_expansions = 1
    experiment.adaptation.max_updates_per_theorem = 4
    experiment.adaptation.plateau_patience = 1
    return experiment


@pytest.fixture
def tiny_ttt_discover_experiment(tiny_inference_experiment: InferenceExperimentConfig) -> InferenceExperimentConfig:
    experiment = tiny_inference_experiment.model_copy(deep=True)
    experiment.run_name = "toy_ttt_discover"
    experiment.search.type = "ttt_discover"
    experiment.runtime.mock_responses = ["intro h", "bad tactic", "exact h", "bad tactic"]
    experiment.adaptation.enabled = True
    experiment.adaptation.loss_type = "entropic"
    experiment.adaptation.rollouts_per_step = 2
    experiment.adaptation.max_updates_per_theorem = 3
    return experiment


@pytest.fixture
def tiny_vllm_experiment(tiny_inference_experiment: InferenceExperimentConfig) -> InferenceExperimentConfig:
    experiment = tiny_inference_experiment.model_copy(deep=True)
    experiment.run_name = "toy_vllm_eval"
    experiment.runtime.type = "vllm"
    experiment.runtime.allow_mock = True
    experiment.runtime.mock_responses = ["intro h", "exact h"]
    return experiment
