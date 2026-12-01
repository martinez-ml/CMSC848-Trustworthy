#!/usr/bin/env bash
#SBATCH --job-name=sparse_circuit_eval
#SBATCH --chdir=/fs/nexus-scratch/martj/steer-interp
#SBATCH --partition=tron
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
set -a && source .env && set +a
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sparse
export PYTHONPATH="$PWD:$PYTHONPATH"

model=meta-llama/Llama-3.2-3B-Instruct \
layer=12 \
learn=ntp \
lp="vectors/Llama-3.2-3B-Instruct/ig2_dim_logit_rtol=1.5.pt" \
method=ig2 \
bash scripts/get_circuits.sh
