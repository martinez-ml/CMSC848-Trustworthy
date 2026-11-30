#!/bin/bash
# single-layer vs multi-layer steering. Run from the repository root: model=... bash scripts/layer_steering.sh

model=${model:-"google/gemma-2-2b-it"}
IFS=' ' read -r -a concepts <<< "${concepts:-"refusal sycophancy nq_swap"}"

# without these variables, layer_steering.py uses its defaults
extra_args=()
if [ -n "$layers" ]; then
    extra_args+=(--layers $layers)  # unquoted on purpose: a space-separated list
fi
if [ -n "$multi_end" ]; then
    extra_args+=(--multi_end "$multi_end")
fi
if [ -n "$scheme" ]; then
    extra_args+=(--scheme "$scheme")
fi
if [ -n "$validity_tol" ]; then
    extra_args+=(--validity_tol "$validity_tol")
fi
# default: 8, or 1 for nq_swap
if [ -n "$batch_size" ]; then
    extra_args+=(--batch_size "$batch_size")
fi

echo "layer steering with $model"

done_concepts=()
failed_concepts=()
for concept in "${concepts[@]}"; do
    echo "calibrating and running $concept"
    # ${arr[@]+...} keeps an empty array from failing under older bash
    if python -u layer_steering.py --model_path "$model" ${extra_args[@]+"${extra_args[@]}"} --concept "$concept" --stage all; then
        done_concepts+=("$concept")
    else
        echo "FAILED: $concept (continuing with the other concepts)"
        failed_concepts+=("$concept")
    fi
done

status=0
if [ ${#done_concepts[@]} -gt 0 ]; then
    python -u analyze_layer_steering.py --model_path "$model" --concepts "${done_concepts[@]}" || status=1
fi
if [ ${#failed_concepts[@]} -gt 0 ]; then
    echo "failed concepts: ${failed_concepts[*]}"
    status=1
fi
exit $status
