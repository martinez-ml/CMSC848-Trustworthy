#!/usr/bin/env bash
#SBATCH --job-name=layer_steer
#SBATCH --chdir=/fs/nexus-scratch/martj/steer-interp
#SBATCH --partition=tron
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
set -a && source .env && set +a
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sparse
export PYTHONPATH="$PWD:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

model="${model:-google/gemma-2-2b-it}" \
concepts="${concepts:-refusal sycophancy nq_swap}" \
bash scripts/layer_steering.sh
