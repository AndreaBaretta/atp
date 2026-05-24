# Data Pipeline

This document describes the ATP data-preparation pipeline currently implemented in this repo:

- source download
- source normalization
- canonical merge
- cleaning and deduplication
- deterministic split assignment
- curriculum feature annotation
- DuckDB catalog generation

The implementation is mainly in:

- [src/atp/pipeline.py](/home/andrea/git/baker/atp/src/atp/pipeline.py:1)
- [src/atp/sources](/home/andrea/git/baker/atp/src/atp/sources)
- [src/atp/normalize.py](/home/andrea/git/baker/atp/src/atp/normalize.py:1)
- [src/atp/clean.py](/home/andrea/git/baker/atp/src/atp/clean.py:1)
- [src/atp/annotate.py](/home/andrea/git/baker/atp/src/atp/annotate.py:1)
- [src/atp/storage.py](/home/andrea/git/baker/atp/src/atp/storage.py:1)

The design is informed by:

- *LeanDojo: Theorem Proving with Retrieval-Augmented Language Models*
- *LeanDojo-v2: A Comprehensive Library for AI-Assisted Theorem Proving in Lean*
- *Lean Workbook: A Large-Scale Lean Problem Set Formalized from Natural Language Math Problems*
- *Formal Mathematics Statement Curriculum Learning*
- *LeanProgress: Guiding Search for Neural Theorem Proving via Proof Progress Prediction*

## Overview

The pipeline converts heterogeneous theorem-proving datasets into a shared internal representation with three canonical tables:

- `theorems`
- `proof_steps`
- `attempts`

There is also an audit table:

- `duplicates`

The current implementation supports two source families:

- **LeanDojo-v2 / Lean benchmark data**
- **Lean Workbook NL/formal paired data**

## Pipeline Stages

### 1. Load and validate config

The pipeline starts by loading a Hydra config and validating it into typed Pydantic models.

- Hydra loading: [src/atp/pipeline.py](/home/andrea/git/baker/atp/src/atp/pipeline.py:27)
- Typed config models: [src/atp/config.py](/home/andrea/git/baker/atp/src/atp/config.py:1)

The main real-data config is:

- [conf/experiment/data_build_real.yaml](/home/andrea/git/baker/atp/conf/experiment/data_build_real.yaml:1)

The fixture/demo config is:

- [conf/experiment/data_build_v1.yaml](/home/andrea/git/baker/atp/conf/experiment/data_build_v1.yaml:1)

### 2. Build the dataset context

The pipeline computes a deterministic `dataset_build_id` from the resolved config and constructs the output paths under:

- `data/raw/`
- `data/normalized/`
- `data/derived/`

Implementation:

- [src/atp/pipeline.py](/home/andrea/git/baker/atp/src/atp/pipeline.py:39)
- [src/atp/storage.py](/home/andrea/git/baker/atp/src/atp/storage.py:126)

### 3. Download source data

The `stage_download()` step instantiates each enabled `DatasetSource` and writes raw source artifacts to disk.

Implementation:

- [src/atp/pipeline.py](/home/andrea/git/baker/atp/src/atp/pipeline.py:67)
- source interface: [src/atp/sources/base.py](/home/andrea/git/baker/atp/src/atp/sources/base.py:1)

#### LeanDojo-v2 source

The LeanDojo source supports:

- local fixture input
- prebuilt artifact input
- local tracing via project hook
- real benchmark archive download

In the real-data config, it downloads the published LeanDojo Benchmark 4 artifact and converts its benchmark JSON into internal raw theorem and proof-step JSONL files.

Implementation:

- [src/atp/sources/lean_dojo_v2.py](/home/andrea/git/baker/atp/src/atp/sources/lean_dojo_v2.py:1)

#### Lean Workbook source

The Lean Workbook source loads data from Hugging Face using `datasets.load_dataset(...)`, then writes raw split JSONL files.

Implementation:

- [src/atp/sources/lean_workbook.py](/home/andrea/git/baker/atp/src/atp/sources/lean_workbook.py:45)

### 4. Normalize source data

The `stage_normalize()` step converts each source into shared canonical theorem and proof-step records.

Implementation:

- [src/atp/pipeline.py](/home/andrea/git/baker/atp/src/atp/pipeline.py:79)

This is where source-specific rows become source-agnostic rows that downstream stages can consume uniformly.

### 5. Merge normalized sources

The `stage_merge()` step concatenates all normalized source outputs and writes the canonical Parquet tables:

- `theorems.parquet`
- `proof_steps.parquet`
- `attempts.parquet`
- `duplicates.parquet` (empty at this stage)

Implementation:

- [src/atp/pipeline.py](/home/andrea/git/baker/atp/src/atp/pipeline.py:95)
- Parquet writing: [src/atp/storage.py](/home/andrea/git/baker/atp/src/atp/storage.py:101)

### 6. Clean and deduplicate

The `stage_clean()` step:

- canonicalizes theorem text
- drops rows missing required canonical fields
- drops non-replayable Lean rows when configured
- deduplicates conservatively
- writes duplicate provenance to `duplicates.parquet`

Implementation:

- [src/atp/pipeline.py](/home/andrea/git/baker/atp/src/atp/pipeline.py:133)
- [src/atp/clean.py](/home/andrea/git/baker/atp/src/atp/clean.py:1)

### 7. Assign deterministic splits

The `stage_split()` step assigns:

- `train`
- `valid_in_distribution`
- `test_hard`

LeanDojo-style rows are grouped by repo commit and top-level namespace/module. Lean Workbook rows preserve declared source split labels when available.

Implementation:

- [src/atp/pipeline.py](/home/andrea/git/baker/atp/src/atp/pipeline.py:157)
- [src/atp/clean.py](/home/andrea/git/baker/atp/src/atp/clean.py:52)

### 8. Annotate curriculum features

The `stage_annotate()` step computes theorem-level and step-level curriculum features and writes the final annotated Parquet tables plus:

- `annotation_summary.json`
- `catalog.duckdb`

Implementation:

- [src/atp/pipeline.py](/home/andrea/git/baker/atp/src/atp/pipeline.py:169)
- [src/atp/annotate.py](/home/andrea/git/baker/atp/src/atp/annotate.py:1)
- DuckDB catalog: [src/atp/storage.py](/home/andrea/git/baker/atp/src/atp/storage.py:146)

## Canonicalization Rules

The pipeline keeps both raw text and canonicalized text.

Current canonicalization behavior:

- trim and collapse repeated whitespace
- normalize line breaks
- strip trailing proof-format noise
- preserve the original raw text fields
- compute hashes only from canonical fields

Implementation:

- [src/atp/normalize.py](/home/andrea/git/baker/atp/src/atp/normalize.py:17)

## Annotation Fields

### `nl_formal_gap_score`

This is a theorem-level score measuring how different the natural-language statement is from the formal Lean statement.

It is only computed when `nl_statement` exists.

Current components:

- token-length mismatch
- math-symbol density mismatch
- identifier overlap penalty
- simple quantifier/operator mismatch checks

Interpretation:

- low score: the informal statement is close to the formal Lean form
- high score: the informal statement is harder to map into Lean

Implementation:

- [src/atp/annotate.py](/home/andrea/git/baker/atp/src/atp/annotate.py:45)

### `proof_replayable`

This is a theorem-level boolean indicating whether the proof should be treated as replayable by the formal environment.

For LeanDojo-derived rows, it may come from the source. If absent, the annotator currently falls back to `has_proof`.

Interpretation:

- `true`: the row should be treated as having a reusable/verifiable proof artifact
- `false`: the row should not be relied on for replay-oriented supervision

Implementation:

- fallback behavior: [src/atp/annotate.py](/home/andrea/git/baker/atp/src/atp/annotate.py:96)

### `difficulty_static`

This is the current offline curriculum difficulty score.

It is deterministic and does not yet use search logs or proof-search outcomes.

It combines:

- proof length / tactic count
- premise and dependency load
- tactic rarity
- goal/context complexity
- statement/proof length
- NL/formal gap, when available

This is the pipeline’s current main hardness score for curriculum learning.

Implementation:

- [src/atp/annotate.py](/home/andrea/git/baker/atp/src/atp/annotate.py:124)

Related fields:

- `difficulty_empirical`: currently `null`
- `difficulty_total`: currently equal to `difficulty_static`

## Data Model

The canonical schemas are defined in:

- [src/atp/normalize.py](/home/andrea/git/baker/atp/src/atp/normalize.py:97)

### `theorems`

One row per theorem/problem.

#### Identity and provenance

- `theorem_id`
- `source_name`
- `source_version`
- `split`
- `repo`
- `repo_commit`
- `lean_version`
- `mathlib_commit`
- `file_path`
- `namespace`
- `decl_name`

#### Formal content

- `formal_statement_raw`
- `formal_statement_canonical`
- `proof_raw`
- `proof_canonical`
- `imports`
- `has_proof`

#### Optional NL/source-specific content

- `nl_statement`
- `nl_proof`
- `informal_tags`
- `source_problem_id`

#### Derived theorem-level fields

- `dependency_count`
- `premise_count`
- `tactic_count`
- `max_goals`
- `statement_token_len`
- `proof_token_len`
- `domain_tags`
- `tactic_rarity_mean`
- `tactic_rarity_max`
- `nl_formal_gap_score`
- `proof_replayable`
- `empirical_solve_prior`
- `difficulty_static`
- `difficulty_empirical`
- `difficulty_total`

Use this table for:

- theorem-level curriculum sampling
- theorem metadata inspection
- source and split statistics

### `proof_steps`

One row per tactic transition.

#### Core proof-step fields

- `step_id`
- `theorem_id`
- `step_idx`
- `goal_before`
- `local_context_before`
- `tactic`
- `goal_after`
- `error_type`
- `used_premises`
- `retrieved_premises`
- `is_success`

#### Derived step-level fields

- `goal_token_len`
- `context_size`
- `used_premise_count`
- `retrieved_premise_count`
- `tactic_rarity`
- `branching_proxy`

Use this table for:

- next-tactic supervision
- tactic-level curriculum features
- later proof-search policy/value data

### `attempts`

This is a forward-compatible stub for future proof-search / RL trajectory logging.

Fields:

- `attempt_id`
- `theorem_id`
- `run_id`
- `search_algo`
- `solved`
- `expansions`
- `unique_states`
- `max_depth`
- `wall_time_s`
- `reward_total`
- `trajectory_ref`

Right now the data-prep pipeline creates this table but does not populate it with real search trajectories yet.

### `duplicates`

This is an audit/debug artifact, not a training table.

It stores rows dropped during deduplication so duplicate provenance is inspectable after cleaning.

## Output Layout

The pipeline writes:

- raw source artifacts under `data/raw/{source_name}/{source_version}/`
- normalized source artifacts under `data/normalized/{source_name}/{source_version}/`
- derived canonical artifacts under `data/derived/{dataset_build_id}/`

Each derived build currently contains:

- `theorems.parquet`
- `proof_steps.parquet`
- `attempts.parquet`
- `duplicates.parquet`
- `manifest.json`
- `annotation_summary.json`
- `catalog.duckdb`

## Current Scope

This document covers the data-preparation half of the system only.

The broader repo now also includes:

- pretraining and curriculum sampling
- frozen proving with Beam and MCGS
- theorem-local online RL with ephemeral LoRA updates
- trajectory logging and export

Those runtime pieces are documented separately in:

- [docs/pretraining.md](/home/andrea/git/baker/atp/docs/pretraining.md:1)
- [docs/inference.md](/home/andrea/git/baker/atp/docs/inference.md:1)
