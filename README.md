# What Drives Representation Steering? A Mechanistic Case Study on Steering Refusal

This repository accompanies the paper "What Drives Representations Steering? A Mechanistic Case Study on Steering Refusal", accepted in Proceedings of EMNLP 2026. For reproducibility, we provide code to reproduce the main results, as well as data from the original results.

Paper: https://arxiv.org/abs/2604.08524

## Setup

To download requirements:
We use Python 3.11. To install dependencies, create a conda environment with
```
conda create --name <env> --file requirements.txt
```

## Reproducing Main Results

We adapt code from https://github.com/andyrdt/refusal_direction to generate steered and unsteered rollouts on harmful and harmless questions. We adapt code from https://github.com/saprmarks/feature-circuits to perform attribution patching.
Below are instructions to reproduce results for a model, such as meta-llama/Llama-3.2-3B-Instruct.

### Difference-in-Means Vector Pipeline
To generate steered and unsteered rollouts on harmless and harmful questions for a model and obtain the best Difference-in-Means vector:
```
python -m refusal_direction.pipeline.run_pipeline --model_path meta-llama/Llama-3.2-3B-Instruct
```

From our paper, the best layer for meta-llama/Llama-3.2-3B-Instruct is layer 12. Prepare the attribution patching data for the Difference in Means vector:
```
model=meta-llama/Llama-3.2-3B-Instruct layer=12 learn_type=dim bash scripts/data_preprocess.sh
```

Perform patching on a model with the generated rollouts, run:
```
model=meta-llama/Llama-3.2-3B-Instruct layer=12 learn_type=dim bash scripts/get_circuits.sh
```

To generate circuits at incremental sizes and test their faithfulness:
```
model=meta-llama/Llama-3.2-3B-Instruct bash scripts/faithfulness.sh
```

### Other Vectors
The paper also includes results for steering vectors learned through next token prediction and peference optimization, as well as sparse steering vectors. Apart from the method in which these vectors are obtained, the steps for attribution patching and evaluating circuit faithfulness the same. 
To obtain sparse steering vectors.
```
python obtain_sparse_steer_vec.py \
    --model_path meta-llama/Llama-3.2-3B-Instruct \
    --exp_name <exp_name>
    --save \
```

Learn steering vectors via next token prediction (ntp) and preference optimization (reps):
```
python generate_train_data.py --model meta-llama/Llama-3.2-3B-Instruct
model=meta-llama/Llama-3.2-3B-Instruct layer=12 bash scripts/sweep_hp_ntp.sh
model=meta-llama/Llama-3.2-3B-Instruct layer=12 bash scripts/sweep_hp_reps.sh
```

### Steering Value Vector Inspection
The steering value vector is the input-independent, direct effect that the steering vector has on the attention mechanism's value projection. These value vectors decode to semantically interpretable concepts with vocabulary projection. Code for the svv, and an example is in svv_node.py:
```
python svv_node.py --model_path meta-llama/Llama-3.2-3B-Instruct --learn_type dim
```


### Position-Scheme Steering (QK vs. OV)
When the steering vector is added at every position, each head's steering term is α · g · svv with gain g = Σ_j A_ij c_j, which depends on the attention pattern only through variation in the RMSNorm scales c_j. `position_steering.py` tests whether QK becomes causally important when the vector is added at a single position. It compares three schemes: `all` (every token), `single` (last user-content token) and `last` (final token). The steering coefficient is calibrated per scheme to a matched effect, then attention patterns, keys or queries are frozen to their unsteered values, or the svv is removed from the values, in every layer from the steering layer on.

Concepts: `refusal` (uses the Difference-in-Means vector from the pipeline above, so run it first), `sycophancy` (CAA A/B questions, downloaded from GitHub; the answer is prefilled with `(` for Gemma and with `The answer is (` for other models, see `utils/concept_utils.py`) and `nq_swap` (NQ-Swap knowledge conflicts from the Hugging Face hub, requires `datasets`). Each metric is read at the first response token, so every condition is a single forward pass.
```
python position_steering.py --model_path google/gemma-2-2b-it --concept sycophancy --stage all
```
To run all concepts and the analysis (paired bootstrap of pathway shares, hypothesis tests, plots):
```
model=google/gemma-2-2b-it layer=15 bash scripts/position_steering.sh
```
Results are saved to `position_steering/<model>/`. The batch size defaults to 8, and to 1 for `nq_swap`. A concept that fails does not stop the others, and a scheme that cannot be steered is skipped.

### Layer Steering (One Layer vs. Many)
`layer_steering.py` tests whether QK matters more when the vector is added at one layer than at several. For each start layer L it compares `single_L` (layer L only) with `multi_L` (every layer from L through `--multi_end`, by default the largest swept layer). Each layer uses its own Difference-in-Means vector, computed by the script (including for refusal, so the pipeline above is not needed), and every token is steered unless `--scheme` says otherwise. The two settings of a pair are calibrated to the same effect, and the interventions above are applied to every layer from L on. The hypothesis, per start layer, is that freezing attention patterns removes more of the effect under `single_L` than under `multi_L`.
```
model=google/gemma-2-2b-it bash scripts/layer_steering.sh
model=google/gemma-2-2b-it concepts=refusal layers="9 12 15 18" multi_end=20 bash scripts/layer_steering.sh
```
On the cluster, submit `run_layer_steering.sh` with `sbatch`. Results, including `analysis.json` and `layer_shares.png`, are saved to `layer_steering/<model>/`. Later vectors have fewer attention layers after them, which alone can lower the QK share of `multi_L`, so read the pair tests together with how the single-layer share changes with depth. Settings with different start layers are not matched to each other.

### Citing this work
If you find this work useful in your research, consider citing our paper:

```
@misc{cheng2026drivesrepresentationsteeringmechanistic,
      title={What Drives Representation Steering? A Mechanistic Case Study on Steering Refusal}, 
      author={Stephen Cheng and Sarah Wiegreffe and Dinesh Manocha},
      year={2026},
      eprint={2604.08524},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2604.08524}, 
}
```
