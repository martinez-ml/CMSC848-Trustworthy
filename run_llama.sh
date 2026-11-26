#!/usr/bin/env bash
#SBATCH --job-name=dim_llama3b
#SBATCH --chdir=/fs/nexus-scratch/martj/steer-interp
#SBATCH --partition=tron
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Load .env variables (HF_HOME, TMPDIR, HF_TOKEN)
set -a && source .env && set +a

# Activate Conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sparse

# Ensure current directory is on Python's module path
export PYTHONPATH="$PWD:$PYTHONPATH"

# Run the pipeline
python -m refusal_direction.pipeline.run_pipeline \
    --model_path meta-llama/Llama-3.2-3B-Instruct