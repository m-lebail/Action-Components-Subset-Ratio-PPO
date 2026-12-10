#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 {10|30|40|50}" >&2
  exit 2
fi

n=$1
case "$n" in
  10|30|40|50) ;;
  *)
    echo "Unsupported number of agents: $n (expected 10, 30, 40 or 50)" >&2
    exit 2
    ;;
esac

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/../.." && pwd)
scenario="lifelong_n${n}_open"
factorization="autoregressive"
config_dir="$repo_root/lifelong_mapf/configs/$scenario/$factorization"
output_dir="lifelong_mapf/reproduction_runs/$scenario/$factorization"

methods=(
  joint_component_ratio_ppo
  single_component_ratio_ppo
  single_component_ratio_ppo_with_mtw
  adjacent_component_subset_ppo_k5
  adjacent_component_subset_ppo_k5_with_mtw
)

cd "$repo_root"
for method in "${methods[@]}"; do
  for seed in 1 2 3 4 5; do
    run_name="${scenario}_${factorization}_${method}_seed${seed}"
    final_checkpoint="$output_dir/$run_name/policy.pt"
    if [[ -f "$final_checkpoint" ]]; then
      echo "Skipping completed run: $run_name"
      continue
    fi

    python -m lifelong_mapf.train \
      --config "$config_dir/$method.yaml" \
      --seed "$seed" \
      --output-dir "$output_dir" \
      --run-name "$run_name" \
      --no-use-wandb
  done
done
