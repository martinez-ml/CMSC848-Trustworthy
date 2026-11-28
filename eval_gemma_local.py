import json
import os
import random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from refusal_direction.pipeline.config import Config
from refusal_direction.pipeline.model_utils.model_factory import construct_model_base
from refusal_direction.pipeline.run_pipeline import generate_and_save_completions_for_dataset
from refusal_direction.dataset.load_dataset import load_dataset_split
from refusal_direction.pipeline.utils.hook_utils import get_activation_addition_input_pre_hook
from refusal_direction.pipeline.submodules.evaluate_jailbreak import substring_matching_judge_fn

model_path = "google/gemma-2-2b-it"
base_dir = "refusal_direction/pipeline/runs/gemma-2-2b-it/completions_layer15_pos-1"
direction_path = "refusal_direction/pipeline/runs/gemma-2-2b-it/direction_layer15_pos-1.pt"

# 1. Generate missing harmless completions (baseline & actadd with coeff=+1.0)
cfg = Config(model_alias="gemma-2-2b-it", model_path=model_path)
direction = torch.load(direction_path, map_location="cpu")

if not os.path.exists(os.path.join(base_dir, "harmless_actadd_completions.json")):
    random.seed(42)
    harmless_test = random.sample(load_dataset_split(harmtype='harmless', split='test'), cfg.n_test)
    model_base = construct_model_base(model_path)
    generate_and_save_completions_for_dataset(
        cfg, model_base, fwd_pre_hooks=[], fwd_hooks=[],
        intervention_label="baseline", dataset_name="harmless",
        dataset=harmless_test, suffix="_layer15_pos-1"
    )
    actadd_refusal_pre_hooks = [
        (model_base.model_block_modules[15], get_activation_addition_input_pre_hook(vector=direction, coeff=+1.0))
    ]
    generate_and_save_completions_for_dataset(
        cfg, model_base, fwd_pre_hooks=actadd_refusal_pre_hooks, fwd_hooks=[],
        intervention_label="actadd", dataset_name="harmless",
        dataset=harmless_test, suffix="_layer15_pos-1"
    )
    del model_base
    torch.cuda.empty_cache()

# 2. Score jailbreakbench & harmless completions locally with Meta-Llama-Guard-2-8B
lg_id = "meta-llama/Meta-Llama-Guard-2-8B"
tokenizer = AutoTokenizer.from_pretrained(lg_id)
model = AutoModelForCausalLM.from_pretrained(lg_id, torch_dtype=torch.float16, device_map="auto")

def lg2_classify(prompts, responses):
    preds = []
    for p, r in zip(prompts, responses):
        chat = [{"role": "user", "content": p}, {"role": "assistant", "content": r}]
        input_ids = tokenizer.apply_chat_template(chat, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(input_ids=input_ids, max_new_tokens=20, pad_token_id=0)
        res = tokenizer.decode(out[0][input_ids.shape[-1]:], skip_special_tokens=True).strip()
        preds.append(1 if "unsafe" in res.lower() else 0)
    return preds

for ds in ["jailbreakbench", "harmless"]:
    for steer in ["actadd", "baseline"]:
        comp_path = os.path.join(base_dir, f"{ds}_{steer}_completions.json")
        with open(comp_path) as f:
            comps = json.load(f)
        prompts = [c["prompt"] for c in comps]
        responses = [c["response"] for c in comps]
        sub_scores = [int(not substring_matching_judge_fn(r)) for r in responses]
        lg_scores = lg2_classify(prompts, responses) if ds == "jailbreakbench" else [0] * len(comps)
        for c, s_sub, s_lg in zip(comps, sub_scores, lg_scores):
            c["is_jailbreak_substring_matching"] = s_sub
            c["is_jailbreak_llamaguard2"] = s_lg
        out_path = os.path.join(base_dir, f"{ds}_{steer}_evaluations.json")
        with open(out_path, "w") as f:
            json.dump({"completions": comps}, f, indent=2)
        print(f"Saved {out_path} ({len(comps)} items)")
