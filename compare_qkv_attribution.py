import re
import torch as t
from collections import defaultdict

circuits = {
    "Dense Single-Layer (3072 dims)": "steer-interp-results/circuits/Llama-3.2-3B-Instruct/ig2_dim_logit/patching_results.pt",
    "Sparse Single-Layer rtol=1.5 (123 dims)": "steer-interp-results/circuits/Llama-3.2-3B-Instruct/ig2_ntp_logit/patching_results.pt",
}

for label, path in circuits.items():
    res = t.load(path, map_location="cpu")
    edges = res["edges"]
    totals = {"Q": 0.0, "K": 0.0, "V": 0.0, "MLP": 0.0, "Other": 0.0}
    direct_l12 = {"Q": 0.0, "K": 0.0, "V": 0.0, "MLP": 0.0}
    layer_totals = defaultdict(lambda: {"Q": 0.0, "K": 0.0, "V": 0.0, "MLP": 0.0})

    for up_key, down_dict in edges.items():
        is_l12_up = bool(re.search(r'(?:^|[._])12(?:$|[._])', str(up_key)))
        for down_key, val in down_dict.items():
            if not isinstance(val, t.Tensor):
                continue
            mag = val.abs().sum().item()
            k_str = str(down_key).lower()

            m = re.search(r'(?:layers\.|attn_|mlp_)(\d+)', k_str)
            layer_idx = int(m.group(1)) if m else None

            if k_str.endswith("_q"):
                comp = "Q"
            elif k_str.endswith("_k"):
                comp = "K"
            elif k_str.endswith("_v"):
                comp = "V"
            elif "mlp" in k_str:
                comp = "MLP"
            else:
                comp = "Other"

            totals[comp] += mag
            if layer_idx is not None and comp in layer_totals[layer_idx]:
                layer_totals[layer_idx][comp] += mag
            if is_l12_up and comp in direct_l12:
                direct_l12[comp] += mag

    grand_total = sum(totals.values()) or 1.0
    attn_total = (totals["Q"] + totals["K"] + totals["V"]) or 1.0
    d_attn = (direct_l12["Q"] + direct_l12["K"] + direct_l12["V"]) or 1.0

    print(f"\n================ {label} ================")
    for comp, mag in totals.items():
        print(f"  {comp:<6}: {mag:12.4f} ({100.0 * mag / grand_total:5.2f}%)")
    print(f"  Q+V Share (all edges)     : {100.0 * (totals['Q'] + totals['V']) / grand_total:5.2f}%")
    print(f"  Q+V Share (within Attn)   : {100.0 * (totals['Q'] + totals['V']) / attn_total:5.2f}% | Q/K Ratio: {totals['Q'] / (totals['K'] or 1e-9):.3f}")
    print(f"  Direct Layer-12 Outgoing  : Q={direct_l12['Q']:.3f}, K={direct_l12['K']:.3f}, V={direct_l12['V']:.3f}, MLP={direct_l12['MLP']:.3f} | Q+V/Attn: {100.0 * (direct_l12['Q'] + direct_l12['V']) / d_attn:5.2f}%")

    print("\n  Layer-by-layer Attn share (Q+V % of Q+K+V):")
    for l in sorted(layer_totals.keys()):
        lt = layer_totals[l]
        l_attn = lt["Q"] + lt["K"] + lt["V"]
        if l_attn > 0:
            l_qv = 100.0 * (lt["Q"] + lt["V"]) / l_attn
            print(f"    Layer {l:2d} | Q: {lt['Q']:8.3f} | K: {lt['K']:8.3f} | V: {lt['V']:8.3f} | MLP: {lt['MLP']:8.3f} | Q+V/Attn: {l_qv:5.1f}%")
