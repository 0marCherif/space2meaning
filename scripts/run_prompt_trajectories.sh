#!/usr/bin/env bash
# Regenerate the prompt-variant trajectory runs and their manual-review CSVs.
set -euo pipefail

cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

declare -A LABELS=(
  [city]=CITIES
  [concept]=CONCEPT
  [dish]=DISH
  [object]=OBJECT
  [person]=PERSON
)

for name in city concept dish object person; do
  label="${LABELS[$name]}"
  config="configs/trajectory_prompt_${name}.yaml"
  echo "=== ${label}: ${config} ($(date -u +%H:%M:%SZ)) ==="

  log="/tmp/traj_${name}.log"
  uv run space-to-meaning trajectories --config "$config" 2>&1 | tee "$log"

  run_dir="$(sed -n 's/^Run directory: //p' "$log" | tail -1)"
  if [[ -z "$run_dir" ]]; then
    echo "Could not determine the run directory for ${name}." >&2
    exit 1
  fi

  uv run python scripts/export_manual_review.py \
    --run-dir "$run_dir" \
    --output "reports/manual_review_positions_${label}.csv"
  echo "=== ${label} done ($(date -u +%H:%M:%SZ)) ==="
done
