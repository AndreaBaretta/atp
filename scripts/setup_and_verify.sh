#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${ATP_MAMBA_PREFIX:-$ROOT_DIR/.mamba/atp}"
PYTHON_VERSION="${ATP_PYTHON_VERSION:-3.12}"
MAMBA_BIN="${ATP_MAMBA_BIN:-}"

echo "[atp] repo root: $ROOT_DIR"
echo "[atp] mamba env prefix: $ENV_PREFIX"

if [[ -z "$MAMBA_BIN" ]]; then
  if command -v mamba >/dev/null 2>&1; then
    MAMBA_BIN="$(command -v mamba)"
  elif [[ -x "$HOME/miniforge3/bin/mamba" ]]; then
    MAMBA_BIN="$HOME/miniforge3/bin/mamba"
  elif [[ -x "/home/andrea/miniforge3/bin/mamba" ]]; then
    MAMBA_BIN="/home/andrea/miniforge3/bin/mamba"
  fi
fi

if [[ -z "$MAMBA_BIN" || ! -x "$MAMBA_BIN" ]]; then
  echo "[atp] error: could not find a Linux mamba executable" >&2
  exit 1
fi

mkdir -p "$ROOT_DIR/.mamba"

if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  echo "[atp] creating mamba environment"
  "$MAMBA_BIN" create -y -p "$ENV_PREFIX" "python=${PYTHON_VERSION}" pip
else
  echo "[atp] reusing existing mamba environment"
fi

echo "[atp] installing uv into the mamba environment"
"$MAMBA_BIN" run -p "$ENV_PREFIX" python -m pip install --upgrade pip uv

UV_BIN="$ENV_PREFIX/bin/uv"
if [[ ! -x "$UV_BIN" ]]; then
  echo "[atp] error: uv binary was not installed at $UV_BIN" >&2
  exit 1
fi

cd "$ROOT_DIR"

echo "[atp] generating uv.lock"
"$UV_BIN" lock

echo "[atp] syncing project dependencies into .venv"
"$UV_BIN" sync --python "$ENV_PREFIX/bin/python" --extra test --extra integration

echo "[atp] running syntax compilation"
.venv/bin/python -m compileall src tests

echo "[atp] running unit tests"
.venv/bin/pytest -q tests -m "not integration"

echo "[atp] running integration tests"
.venv/bin/pytest -q tests -m integration

echo "[atp] done"
