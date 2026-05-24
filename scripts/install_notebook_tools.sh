#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$ROOT_DIR"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "[atp] .venv missing; bootstrapping project first"
  bash scripts/setup_and_verify.sh
fi

if [[ ! -x ".mamba/atp/bin/uv" ]]; then
  echo "[atp] uv missing from the bootstrap environment; re-running setup"
  bash scripts/setup_and_verify.sh
fi

echo "[atp] adding notebook dependencies to the project"
.mamba/atp/bin/uv add --dev ipykernel jupyter

echo "[atp] syncing the environment"
.mamba/atp/bin/uv sync --extra test --extra integration

echo "[atp] verifying notebook tooling"
.venv/bin/python -m ipykernel --version
.venv/bin/python -m jupyter --version

echo "[atp] done"
