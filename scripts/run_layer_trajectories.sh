#!/usr/bin/env bash
# H2 (trajectory direction consistency) with injection before decoder blocks 10, 20, 30.
# SUFFIX=_add runs the additive-injection variant (h_L[X] + s*V).
set -euo pipefail

cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

for layer in 10 20 30; do
  config="configs/trajectory_layer${layer}${SUFFIX:-}.yaml"
  echo "=== layer ${layer}: ${config} ($(date -u +%H:%M:%SZ)) ==="
  log="/tmp/traj_layer${layer}.log"
  uv run space-to-meaning trajectories --config "$config" 2>&1 | tee "$log"
  run_dir="$(sed -n 's/^Run directory: //p' "$log" | tail -1)"
  [[ -n "$run_dir" ]] || { echo "No run directory for layer ${layer}" >&2; exit 1; }
  uv run space-to-meaning analyze --run-dir "$run_dir"
  echo "=== layer ${layer} done ($(date -u +%H:%M:%SZ)) ==="
done
