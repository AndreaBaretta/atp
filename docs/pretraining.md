# Pretraining and Curriculum

This document describes the pretraining stack implemented on top of the ATP data pipeline.

The implementation is centered around:

- canonical theorem/proof-step tables from [docs/data-pipeline.md](/home/andrea/git/baker/atp/docs/data-pipeline.md:1)
- task-view generation in [src/atp/views/builder.py](/home/andrea/git/baker/atp/src/atp/views/builder.py:1)
- curriculum sampling in [src/atp/curriculum/sampler.py](/home/andrea/git/baker/atp/src/atp/curriculum/sampler.py:1)
- the HF/QLoRA backend in [src/atp/train/hf_qlora.py](/home/andrea/git/baker/atp/src/atp/train/hf_qlora.py:1)

The design is informed by:

- *Formal Mathematics Statement Curriculum Learning*
- *LeanDojo*
- *LeanDojo-v2*
- *Lean Workbook*

## Architecture

The pretraining stack is intentionally modular:

- `TaskViewBuilder`
  converts canonical Parquet data into supervised examples
- `CurriculumSampler`
  controls task mixture and difficulty ordering
- `TrainerBackend`
  owns model/tokenizer load, adapter setup, optimization, checkpointing
- `OfflineEvaluator`
  evaluates held-out examples with the same prompt format

These interfaces are defined in [src/atp/core/interfaces.py](/home/andrea/git/baker/atp/src/atp/core/interfaces.py:1).

## Task Views

The implemented task views are:

- `next_tactic`
- `proof_suffix`
- `theorem_to_proof`
- `nl_to_formal`
- `nl_formal_to_proof`

All examples are normalized into `TrainingExample` records with:

- `example_id`
- `theorem_id`
- `task_type`
- `split`
- `source_name`
- `difficulty`
- `prompt_fields`
- `target_text`
- `metadata`

The default view builder is:

- [CanonicalTaskViewBuilder](/home/andrea/git/baker/atp/src/atp/views/builder.py:20)

## Prompt Format

All tasks use one shared prompt formatter in:

- [src/atp/core/prompting.py](/home/andrea/git/baker/atp/src/atp/core/prompting.py:1)

The formatter emits explicit task-labeled prompts rather than model-specific chat templates.

Typical prompt sections:

- `Task: ...`
- `NL Statement: ...`
- `Formal Statement: ...`
- `Goal: ...`
- `Local Context: ...`
- `Retrieved Premises: ...`
- `Proof Prefix: ...`
- `Answer:`

Formatter metadata is saved with checkpoints so later proving/eval paths can reuse the same layout.

## Curriculum Learning

Curriculum learning is implemented as a sampler over `TrainingExample` records, not as trainer-specific logic.

Current signals:

- theorem-level `difficulty_total`
- task type
- theorem source
- proof length proxy
- NL/formal availability

Current schedules:

- `static_easy_to_hard`
- `bucket_mixture`
- `adaptive_from_eval`

`adaptive_from_eval` is currently a placeholder that preserves config compatibility without changing sampling behavior yet.

Default task mixture:

- 45% `next_tactic`
- 25% `proof_suffix`
- 15% `theorem_to_proof`
- 10% `nl_to_formal`
- 5% `nl_formal_to_proof`

Current implementation:

- [src/atp/curriculum/sampler.py](/home/andrea/git/baker/atp/src/atp/curriculum/sampler.py:1)

## HF/QLoRA Backend

The reference backend is:

- [HFQIoRATrainerBackend](/home/andrea/git/baker/atp/src/atp/train/hf_qlora.py:1)

Supported behavior:

- load a Hugging Face causal LM or a local toy GPT-2 model
- build LoRA adapters with `peft`
- optional 4-bit quantization when CUDA is available
- run causal-LM SFT on formatted examples
- save adapter artifacts
- optionally save a merged full-model checkpoint
- save tokenizer and formatter metadata

For tests and offline smoke runs, the repo also includes:

- [ToyTokenizer / toy GPT-2 builder](/home/andrea/git/baker/atp/src/atp/train/toy.py:1)

This keeps training tests fully local and deterministic.

## Config Groups

Implemented config groups:

- [conf/model](/home/andrea/git/baker/atp/conf/model)
- [conf/trainer](/home/andrea/git/baker/atp/conf/trainer)
- [conf/curriculum](/home/andrea/git/baker/atp/conf/curriculum)
- [conf/views](/home/andrea/git/baker/atp/conf/views)
- [conf/logging](/home/andrea/git/baker/atp/conf/logging)
- [conf/eval](/home/andrea/git/baker/atp/conf/eval)
- [conf/experiment](/home/andrea/git/baker/atp/conf/experiment)

Reference experiments:

- [gemma_hf_qlora_pretrain.yaml](/home/andrea/git/baker/atp/conf/experiment/gemma_hf_qlora_pretrain.yaml:1)
- [toy_hf_pretrain_smoke.yaml](/home/andrea/git/baker/atp/conf/experiment/toy_hf_pretrain_smoke.yaml:1)

## Commands

CLI commands added for pretraining:

- `python -m atp.cli train prepare_views`
- `python -m atp.cli train sft`
- `python -m atp.cli train eval_offline`

## Artifacts

Pretraining artifacts are written under:

- `runs/train/{run_id}/`

Current outputs include:

- `adapter/`
- `merged_model/` when enabled
- `tokenizer/`
- `formatter_metadata.json`
- `metrics.jsonl`
- `summary.json`
- `manifest.json`

## Current Limits

- only `hf_qlora` is fully implemented
- `Unsloth` is not implemented yet
- `adaptive_from_eval` does not yet consume proving/search metrics
- current offline evaluation is loss-based only
