import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from refusal_direction.pipeline.submodules.evaluate_jailbreak import substring_matching_judge_fn

base_dir = "refusal_direction/pipeline/runs/Llama-3.2-3B-Instruct/completions_layer12_pos-4"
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
