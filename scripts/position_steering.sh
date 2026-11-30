#!/bin/bash
# run from the repository root: model=... bash scripts/position_steering.sh

model=${model:-"google/gemma-2-2b-it"}
IFS=' ' read -r -a concepts <<< "${concepts:-"refusal sycophancy nq_swap"}"

# without layer=..., position_steering.py uses the model's default layer from config_act_patch.py
extra_args=()
if [ -n "$layer" ]; then
    extra_args+=(--layer "$layer")
fi
# default: 8, or 1 for nq_swap. Lower this if the GPU runs out of memory
if [ -n "$batch_size" ]; then
    extra_args+=(--batch_size "$batch_size")
fi

echo "position-scheme steering with $model at layer ${layer:-default}"

failed_concepts=()
for concept in "${concepts[@]}"; do
    echo "calibrating and running $concept"
    # ${arr[@]+...} keeps an empty array from failing under older bash
    if ! python -u position_steering.py --model_path "$model" ${extra_args[@]+"${extra_args[@]}"} --concept "$concept" --stage all; then
        echo "FAILED: $concept (continuing with the other concepts)"
        failed_concepts+=("$concept")
    fi
done

# analyze every concept that has results, including earlier runs, but not the ones that just failed
analyze=()
for concept in refusal sycophancy nq_swap; do
    if [ -f "position_steering/${model##*/}/$concept/results.pt" ] && [[ " ${failed_concepts[*]} " != *" $concept "* ]]; then
        analyze+=("$concept")
    fi
done

status=0
if [ ${#analyze[@]} -gt 0 ]; then
    python -u analyze_position_steering.py --model_path "$model" --concepts "${analyze[@]}" || status=1
fi
if [ ${#failed_concepts[@]} -gt 0 ]; then
    echo "failed concepts: ${failed_concepts[*]}"
    status=1
fi
exit $status
