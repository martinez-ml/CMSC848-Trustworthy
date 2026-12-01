#!/usr/bin/env bash
#SBATCH --job-name=gemma_dense_extract
#SBATCH --chdir=/fs/nexus-scratch/martj/steer-interp
#SBATCH --partition=tron
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
set -a && source .env && set +a
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sparse
export PYTHONPATH="$PWD:$PYTHONPATH"

export model="google/gemma-2-2b-it"
export layer=15
export learn="dim"
export lp="none"
export method="ig2"

echo "=== Step 0: Generating harmless completions & local LlamaGuard2 evaluations ==="
python -u eval_gemma_local.py

echo "=== Step 1: Generating 4 contrastive KL parquets for Gemma-2-2B (layer=15, pos=-1) ==="
bash scripts/data_preprocess.sh

echo "=== Step 2: Running 4-split dense EAP-IG baseline & aggregating patching_results.pt ==="
bash scripts/get_circuits.sh

echo "=== Step 3: Extracting pruned sparse vectors (rtol=0.1 ... 2.5) ==="
python obtain_sparse_steer_vec.py \
    --model_path "$model" \
    --exp_name "${method}_${learn}_logit" \
    --learn_type "$learn"
