#!/usr/bin/env bash
#SBATCH --job-name=gemma_sparse_eval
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

model=google/gemma-2-2b-it \
layer=15 \
learn=ntp \
lp=vectors/gemma-2-2b-it/ig2_dim_logit_rtol=1.5.pt \
method=ig2 \
bash scripts/get_circuits.sh

python - << 'PYEOF'
import torch as t
import re
from collections import defaultdict

paths = {
    "Gemma-2-2B Dense (2304 dims)": "steer-interp-results/circuits/gemma-2-2b-it/ig2_dim_logit/patching_results.pt",
    "Gemma-2-2B Sparse rtol=1.5 (120 dims)": "steer-interp-results/circuits/gemma-2-2b-it/ig2_ntp_logit/patching_results.pt",
}

for label, path in paths.items():
    data = t.load(path, map_location="cpu")
    edges = data["edges"]
    layer_qkv = defaultdict(lambda: {"q": 0.0, "k": 0.0, "v": 0.0, "mlp": 0.0})

    for _, down_dict in edges.items():
        for down_key, val in down_dict.items():
            if not isinstance(val, t.Tensor):
                continue
            mass = val.abs().sum().item()
            k_str = str(down_key)
            m = re.search(r"(\d+)", k_str)
            if not m:
                continue
            lyr = int(m.group(1))
            if k_str.endswith("_q"):
                layer_qkv[lyr]["q"] += mass
            elif k_str.endswith("_k"):
                layer_qkv[lyr]["k"] += mass
            elif k_str.endswith("_v"):
                layer_qkv[lyr]["v"] += mass
            elif "mlp" in k_str:
                layer_qkv[lyr]["mlp"] += mass

    print(f"\n================ {label} ================")
    tot_q = sum(layer_qkv[l]["q"] for l in range(15, 26))
    tot_k = sum(layer_qkv[l]["k"] for l in range(15, 26))
    tot_v = sum(layer_qkv[l]["v"] for l in range(15, 26))
    tot_attn = tot_q + tot_k + tot_v + 1e-12
    print(f"Downstream (L15-25) Attn Share -> Q: {100*tot_q/tot_attn:.1f}%, K: {100*tot_k/tot_attn:.1f}%, V: {100*tot_v/tot_attn:.1f}% (Q+V = {100*(tot_q+tot_v)/tot_attn:.1f}%)")
    for l in range(15, 26):
        q, k, v, mlp = layer_qkv[l]["q"], layer_qkv[l]["k"], layer_qkv[l]["v"], layer_qkv[l]["mlp"]
        print(f"  L{l:02d} | Q: {q:8.3f} | K: {k:8.3f} | V: {v:8.3f} | MLP: {mlp:8.3f}")
PYEOF
