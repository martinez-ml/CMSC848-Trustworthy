#!/bin/bash
# run from the repository root: model=... bash scripts/position_steering.sh

set -e

model=${model:-"google/gemma-2-2b-it"}
IFS=' ' read -r -a concepts <<< "${concepts:-"refusal sycophancy nq_swap"}"

# without layer=..., position_steering.py uses the model's default layer from config_act_patch.py
extra_args=()
if [ -n "$layer" ]; then
    extra_args+=(--layer "$layer")
fi
# lower this if the GPU runs out of memory (NQ-Swap prompts are long)
if [ -n "$batch_size" ]; then
    extra_args+=(--batch_size "$batch_size")
fi

echo "position-scheme steering with $model at layer ${layer:-default}"

for concept in "${concepts[@]}"; do
    echo "calibrating and running $concept"
    # ${arr[@]+...} keeps an empty array from failing under older bash
    python -u position_steering.py --model_path "$model" ${extra_args[@]+"${extra_args[@]}"} --concept "$concept" --stage all
done

python -u analyze_position_steering.py --model_path "$model" --concepts "${concepts[@]}"
