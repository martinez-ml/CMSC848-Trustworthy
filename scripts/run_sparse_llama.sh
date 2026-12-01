#!/usr/bin/env bash
#SBATCH --job-name=sparse_llama3b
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

# 1. Classify completions locally with Meta-Llama-Guard-2-8B

# 2. Prepare attribution patching data for all 4 contrastive splits

# 3. Run EAP-IG attribution patching and aggregate into ig2_dim_logit
model=meta-llama/Llama-3.2-3B-Instruct layer=12 learn=dim method=ig2 bash scripts/get_circuits.sh

# 4. Extract and save sparse steering vectors (grad, bottom-k, random)
python obtain_sparse_steer_vec.py \
    --model_path meta-llama/Llama-3.2-3B-Instruct \
    --exp_name ig2_dim_logit \
    --learn_type dim \
    --save
