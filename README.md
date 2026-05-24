# ATP

Lean theorem proving dataset preparation pipeline.

This repo currently implements the first half of the ATP pipeline:

- dataset download
- source normalization
- canonical Parquet export
- cleaning and deduplication
- deterministic split assignment
- curriculum feature annotation
- DuckDB catalog generation

The implementation is inspired by:

- *LeanDojo: Theorem Proving with Retrieval-Augmented Language Models*
- *LeanDojo-v2: A Comprehensive Library for AI-Assisted Theorem Proving in Lean*
- *Lean Workbook: A Large-Scale Lean Problem Set Formalized from Natural Language Math Problems*
- *Formal Mathematics Statement Curriculum Learning*
- *LeanProgress: Guiding Search for Neural Theorem Proving via Proof Progress Prediction*

## Requirements

- Linux or WSL
- `mamba` installed on the Linux side
- Python is managed through `mamba`

This repo assumes your Linux-side `mamba` is available at either:

- `mamba` on `PATH`, or
- `/home/<user>/miniforge3/bin/mamba`

The setup script also accepts an explicit override through `ATP_MAMBA_BIN`.

## Setup From Clone

Clone the repo and enter it:

```bash
git clone <your-repo-url> atp
cd atp
```

Run the one-shot setup and verification script:

```bash
bash scripts/setup_and_verify.sh
```

That script does all of the following:

1. Creates a local `mamba` environment at `.mamba/atp`
2. Installs `uv` into that environment
3. Generates `uv.lock`
4. Uses `uv sync` to create a project virtualenv at `.venv`
5. Runs a syntax compilation pass
6. Runs unit tests
7. Runs integration tests

If your Linux-side `mamba` is not on `PATH`, point the script at it directly:

```bash
ATP_MAMBA_BIN=/home/andrea/miniforge3/bin/mamba bash scripts/setup_and_verify.sh
```

If you want a different local environment path or Python version:

```bash
ATP_MAMBA_PREFIX="$(pwd)/.mamba/atp" ATP_PYTHON_VERSION=3.12 bash scripts/setup_and_verify.sh
```

## Environment Layout

The repo uses two local environments:

- `.mamba/atp`
  A local `mamba` environment used to provide the Python interpreter and bootstrap tooling.

- `.venv`
  The project virtual environment created by `uv sync`, where the package and Python dependencies are installed.

The flow is:

1. `mamba` creates the base Python environment
2. `uv` is installed into that environment
3. `uv` resolves and installs project dependencies into `.venv`
4. tests and CLI commands run from `.venv`

## Running Tests

After setup, you can rerun tests directly:

```bash
.venv/bin/pytest -q tests -m "not integration"
.venv/bin/pytest -q tests -m integration
```

## Running The Data Pipeline

The CLI is exposed as `python -m atp.cli`.

Available dataset stages:

```bash
.venv/bin/python -m atp.cli dataset download
.venv/bin/python -m atp.cli dataset normalize
.venv/bin/python -m atp.cli dataset merge
.venv/bin/python -m atp.cli dataset clean
.venv/bin/python -m atp.cli dataset split
.venv/bin/python -m atp.cli dataset annotate
.venv/bin/python -m atp.cli dataset build
```

The default config is:

```text
conf/experiment/data_build_v1.yaml
```

Example:

```bash
.venv/bin/python -m atp.cli dataset build --config-name experiment/data_build_v1 --conf-root conf --workspace-root .
```

## Current Outputs

Successful dataset builds write outputs under:

```text
data/raw/{source_name}/{source_version}/
data/normalized/{source_name}/{source_version}/
data/derived/{dataset_build_id}/
```

Each derived build contains:

- `theorems.parquet`
- `proof_steps.parquet`
- `attempts.parquet`
- `duplicates.parquet`
- `manifest.json`
- `annotation_summary.json`
- `catalog.duckdb`

## Source Configuration

The current implementation supports:

- LeanDojo-v2-backed Lean formal data
- Lean Workbook NL/formal paired data

Config files live under:

- [conf/source/lean_dojo_v2.yaml](/home/andrea/git/baker/atp/conf/source/lean_dojo_v2.yaml:1)
- [conf/source/lean_workbook.yaml](/home/andrea/git/baker/atp/conf/source/lean_workbook.yaml:1)

For fast local testing, the integration tests use fixture-backed source inputs under:

- [tests/fixtures](/home/andrea/git/baker/atp/tests/fixtures)

## Project Layout

Key code locations:

- [src/atp/config.py](/home/andrea/git/baker/atp/src/atp/config.py:1)
- [src/atp/sources](/home/andrea/git/baker/atp/src/atp/sources)
- [src/atp/normalize.py](/home/andrea/git/baker/atp/src/atp/normalize.py:1)
- [src/atp/clean.py](/home/andrea/git/baker/atp/src/atp/clean.py:1)
- [src/atp/annotate.py](/home/andrea/git/baker/atp/src/atp/annotate.py:1)
- [src/atp/storage.py](/home/andrea/git/baker/atp/src/atp/storage.py:1)
- [src/atp/pipeline.py](/home/andrea/git/baker/atp/src/atp/pipeline.py:1)
- [src/atp/cli.py](/home/andrea/git/baker/atp/src/atp/cli.py:1)

## Notes

- The current implementation covers data preparation only; training, retrieval, search, and RL are not implemented yet.
- `attempts.parquet` exists now as a forward-compatible stub schema for later search/RL trajectory logging.
- The setup script currently generates `uv.lock` locally as part of bootstrapping.
