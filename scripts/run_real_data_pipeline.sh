#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$ROOT_DIR"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "[atp] .venv missing; bootstrapping project first"
  bash scripts/setup_and_verify.sh
fi

echo "[atp] running focused unit coverage for the real-data adapter"
.venv/bin/pytest -q tests/test_leandojo_benchmark_adapter.py tests -m "not integration"

echo "[atp] clearing prior pipeline artifacts"
rm -rf data/raw data/normalized data/derived

echo "[atp] running real-data dataset build"
.venv/bin/python -m atp.cli dataset build --config-name experiment/data_build_real --conf-root conf --workspace-root .

echo "[atp] pipeline output sizes"
du -sh data/raw data/normalized data/derived

echo "[atp] derived builds"
find data/derived -maxdepth 2 -type f | sort
