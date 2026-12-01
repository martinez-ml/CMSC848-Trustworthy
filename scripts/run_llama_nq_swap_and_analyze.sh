#!/usr/bin/env bash
#SBATCH --job-name=pos_steer_llama_nq
#SBATCH --chdir=/fs/nexus-scratch/martj/steer-interp
#SBATCH --partition=tron
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
set -a && source .env && set +a
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sparse
export PYTHONPATH="$PWD:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -u position_steering.py \
    --model_path meta-llama/Llama-3.2-3B-Instruct \
    --concept nq_swap \
    --batch_size 1 \
    --stage all

python -u analyze_position_steering.py \
    --model_path meta-llama/Llama-3.2-3B-Instruct \
    --concepts refusal nq_swap
