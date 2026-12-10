#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
factorization=$(basename "$script_dir")
scenario=$(basename "$(dirname "$script_dir")")
method=$(basename "${BASH_SOURCE[0]}" .sh)
method=${method#run_}
repo_root=$(cd "$script_dir/../../../.." && pwd)
config_path="$repo_root/lifelong_mapf/configs/$scenario/$factorization/$method.yaml"
run_prefix="${scenario}_${factorization}_${method}"
wandb_project=${WANDB_PROJECT:-Subset_Ratio_PPO_LMAPF_N10_Open}

cd "$repo_root"
for seed in 1 2 3 4 5; do
  python -m lifelong_mapf.train \
    --config "$config_path" \
    --seed "$seed" \
    --run-name "${run_prefix}_seed${seed}" \
    --wandb-project "$wandb_project" \
    --wandb-run-name "${run_prefix}_seed${seed}"
done
