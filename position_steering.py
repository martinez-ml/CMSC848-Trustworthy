"""
Is QK bypassed by steering because the vector is added at every position?

The steering vector is added at one layer under three position schemes:
    all:     every token (the setting in the paper)
    single:  only the last user-content token, so the readout must attend to it
    last:    only the final token, where the effect can bypass attention entirely

The coefficient is calibrated per scheme to a matched effect size. Then, in every attention layer
from the steering layer on, we freeze attention patterns (QK), keys, or queries to their unsteered
values, or remove the steering value vector (svv) from the values, and measure how much of the
steering effect survives. All metrics are read at the first response position, so each condition
is a single forward pass.
"""
import torch as t
from nnsight import LanguageModel
from transformers import AutoTokenizer
import json
import math
import os
from tqdm import tqdm

from config_act_patch import dim_layer_map, dim_layer_pos_dict
from data_preprocess import format_input
from generate_freeze import get_steer_attn_submodules
from patching.loading_utils import load_submodules
from svv_node import SVVNode
from utils.concept_utils import CONCEPTS, load_concept_data, sycophancy_prefill, vector_tag
from utils.data_utils import load_steering_vector
from utils.gen_utils import set_seeds

SCHEMES = ['all', 'single', 'last']
CONDITIONS = ['none', 'freeze_qk', 'freeze_k', 'freeze_q', 'no_svv']
# NQ-Swap prompts are long and the test pass keeps attention patterns, which ran a 24 GB GPU out of
# memory at batch size 4
DEFAULT_BATCH_SIZES = {'nq_swap': 1}


def default_batch_size(concept):
    return DEFAULT_BATCH_SIZES.get(concept, 8)


def batched(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]

def _value(x):
    """Tensor behind a saved nnsight object (nnsight 0.4 returns proxies, later versions tensors)."""
    return x if isinstance(x, t.Tensor) else x.value

def get_position_mask(inputs, items, scheme):
    attn_mask = inputs['attention_mask']
    if scheme == 'all':
        return attn_mask.unsqueeze(-1)
    b, n = attn_mask.shape
    if scheme == 'single':
        pos = [it['single_pos'] for it in items]
    elif scheme == 'last':
        pos = [-1] * b
    else:
        raise ValueError(f'unknown scheme {scheme}')
    mask = t.zeros_like(attn_mask)
    mask[t.arange(b), n + t.tensor(pos)] = 1
    return mask.unsqueeze(-1)

def _steer_masked(resid_submod, steer_vec, mask):
    resid_base = resid_submod.get_out_activation().clone()
    shift = mask.to(resid_submod.device, steer_vec.dtype) * steer_vec.to(resid_submod.device)
    resid_submod.set_out_activation(resid_base + shift)


def compute_metric(logits, items, eps=1e-8):
    """
    Steering effect at the first response position: refusal log-odds for refusal,
    logit(target) - logit(other) otherwise. logits: (b, vocab), float.
    """
    rows = t.arange(len(items))
    if items[0]['other_ids'] is None:
        probs = t.softmax(logits.double(), dim=-1)
        p = probs[:, items[0]['target_ids']].sum(dim=-1)
        return (t.log(p + eps) - t.log(1 - p + eps)).float()
    target = t.tensor([it['target_ids'][0] for it in items])
    other = t.tensor([it['other_ids'][0] for it in items])
    return logits[rows, target] - logits[rows, other]

def is_valid(top1, items, base_top1):
    """Format check used to cap the steering coefficient: the top token is still a sensible first token."""
    if items[0]['other_ids'] is None:
        allowed = [set(it['target_ids']) | {b} for it, b in zip(items, base_top1.tolist())]
    else:
        allowed = [set(it['target_ids']) | set(it['other_ids']) for it in items]
    return t.tensor([tok in a for tok, a in zip(top1.tolist(), allowed)], dtype=t.float)


# Attention patterns are the second output of each attention module, which requires eager attention.
# Within a trace, modules must be accessed in the order the forward pass runs them.
# Patterns are (batch, heads, n, n) per layer, so they are moved to the CPU as soon as they are saved.

def base_pass(model, inputs, attns, cache_qk, cache_pattern=True):
    cache = {'pattern': {}, 'k': {}, 'q': {}}
    with t.no_grad(), model.trace(inputs):
        for attn in attns:
            sub = attn.submodule
            if cache_qk:
                cache['q'][attn] = sub.q_proj.output.save()
                cache['k'][attn] = sub.k_proj.output.save()
            if cache_pattern:
                cache['pattern'][attn] = sub.output[1].cpu().save()
        logits = model.lm_head.output[:, -1].save()
    cache = {name: {attn: _value(v) for attn, v in d.items()} for name, d in cache.items()}
    return _value(logits).float().cpu(), cache

def steered_pass(model, inputs, submodules, attns, steer_layer_idx, steer_vec, mask, condition, cache, svv_nodes, gains=True):
    b, n = inputs['input_ids'].shape
    gain_acts = {}
    with t.no_grad(), model.trace(inputs):
        _steer_masked(submodules.resids[steer_layer_idx - 1], steer_vec, mask)
        for attn in attns:
            sub = attn.submodule
            if condition == 'none':
                if gains:
                    pre_ln_in = attn.pre_ln.input.save()
                    # copy the row to the CPU: a saved slice would keep the whole pattern alive
                    pattern_last = sub.output[1][:, :, -1].cpu().save()
                    gain_acts[attn] = (pre_ln_in, pattern_last)
            elif condition == 'freeze_q':
                sub.q_proj.output = cache['q'][attn].to(attn.device)
            elif condition == 'freeze_k':
                sub.k_proj.output = cache['k'][attn].to(attn.device)
            elif condition == 'freeze_qk':
                values = sub.v_proj.output
                values = values.view(b, n, -1, sub.head_dim).transpose(1, 2)
                values = t.repeat_interleave(values, dim=1, repeats=sub.num_key_value_groups)
                attn_out = t.matmul(cache['pattern'][attn].to(attn.device), values)
                sub.o_proj.input = attn_out.transpose(1, 2).reshape(b, n, -1)
            elif condition == 'no_svv':
                # remove alpha * m_j * c_j * (s ⊙ gamma) from the value input, with c_j from the steered run
                node = svv_nodes[attn.layer_idx]
                scales = node.get_pre_rms_norm_stat(attn.pre_ln.input.detach())
                to_subtract = node.pre_ln_norm_v(steer_vec.to(attn.device), scales)
                to_subtract = to_subtract * mask.to(attn.device, to_subtract.dtype)
                sub.v_proj.input = sub.v_proj.input - to_subtract
            else:
                raise ValueError(f'unknown condition {condition}')
        logits = model.lm_head.output[:, -1].save()
    gain_acts = {attn: tuple(_value(v) for v in acts) for attn, acts in gain_acts.items()}
    return _value(logits).float().cpu(), gain_acts


def gain_stats(gain_acts, cache, mask, attn_mask, svv_nodes):
    """
    Steering gain at the readout position, g = sum_j A_Nj m_j c_j, under steered vs. unsteered
    attention (both with the steered norm scales c_j). r = |g_steer - g_base| / g_steer is the share
    of each head's svv term that comes from the attention shift.
    """
    m = mask.squeeze(-1).float().cpu()
    valid = attn_mask.bool().cpu()
    first = valid.float().argmax(dim=-1)
    no_bos = valid.clone()
    no_bos[t.arange(len(first)), first] = False

    def c_range(c, keep):
        hi = t.where(keep, c, -t.inf).amax(dim=-1)
        lo = t.where(keep, c, t.inf).amin(dim=-1)
        return hi - lo

    stats = {k: [] for k in ['r', 'mass_steer', 'mass_base', 'c_range', 'c_range_no_bos']}
    for attn, (pre_ln_in, pattern_last) in gain_acts.items():
        c = svv_nodes[attn.layer_idx].get_pre_rms_norm_stat(pre_ln_in).squeeze(-1).float().cpu()
        a_steer = pattern_last.float().cpu()
        a_base = cache['pattern'][attn][:, :, -1].float().cpu()
        mc = (m * c).unsqueeze(1)
        g_steer = (a_steer * mc).sum(dim=-1)
        g_base = (a_base * mc).sum(dim=-1)
        stats['r'].append((g_steer - g_base).abs() / g_steer.abs().clamp_min(1e-12))
        stats['mass_steer'].append((a_steer * m.unsqueeze(1)).sum(dim=-1))
        stats['mass_base'].append((a_base * m.unsqueeze(1)).sum(dim=-1))
        stats['c_range'].append(c_range(c, valid))
        stats['c_range_no_bos'].append(c_range(c, no_bos))
    # r, mass_*: (b, n_layers, n_heads); c_range*: (b, n_layers)
    return {k: t.stack(v, dim=1) for k, v in stats.items()}


def run_grid(model, tokenizer, model_path, items, submodules, steer_layer_idx, vector, configs, conditions, batch_size, gains=False):
    """
    configs: list of (scheme, alpha). Returns per-example metrics and top-1 tokens for the unsteered
    run and every (scheme, alpha, condition), plus gain statistics for the 'none' condition.
    """
    attns = get_steer_attn_submodules(submodules, steer_layer_idx)
    svv_nodes = {attn.layer_idx: SVVNode(model, attn.layer_idx) for attn in attns}
    cache_qk = any(c in conditions for c in ['freeze_k', 'freeze_q'])
    out = {'base': {'metric': [], 'top1': []}}
    keys = [(s, a, c) for s, a in configs for c in conditions]
    for k in keys:
        out[k] = {'metric': [], 'top1': []}
    gain_out = {(s, a): [] for s, a in configs}

    for batch in tqdm(list(batched(items, batch_size)), desc='Batches'):
        inputs, _ = format_input(tokenizer, model_path, [it['contents'] for it in batch])
        logits, cache = base_pass(model, inputs, attns, cache_qk, gains or 'freeze_qk' in conditions)
        out['base']['metric'].append(compute_metric(logits, batch))
        out['base']['top1'].append(logits.argmax(dim=-1))

        for scheme, alpha in configs:
            mask = get_position_mask(inputs, batch, scheme)
            steer_vec = (alpha * vector).to(t.bfloat16)
            for cond in conditions:
                logits, gain_acts = steered_pass(
                    model, inputs, submodules, attns, steer_layer_idx, steer_vec, mask, cond, cache, svv_nodes, gains
                )
                out[(scheme, alpha, cond)]['metric'].append(compute_metric(logits, batch))
                out[(scheme, alpha, cond)]['top1'].append(logits.argmax(dim=-1))
                if gains and cond == 'none':
                    gain_out[(scheme, alpha)].append(gain_stats(gain_acts, cache, mask, inputs['attention_mask'], svv_nodes))
        del cache
        t.cuda.empty_cache()

    out = {k: {kk: t.cat(vv) for kk, vv in v.items()} for k, v in out.items()}
    if gains:
        out['gains'] = {
            k: {stat: t.cat([g[stat] for g in v]) for stat in v[0]}
            for k, v in gain_out.items() if v  # empty when 'none' is not among the conditions
        }
    return out


def match_alpha(sweep, target, valid, evaluate_one, match_tol=0.05, max_bisect=10):
    """
    Bisects the first interval of valid grid points that reaches the target effect. sweep is a list of
    points in increasing alpha, and evaluate_one(alpha) returns a new point. Returns the closest valid
    point found, with 'matched' set if it is within match_tol (relative) of the target.
    """
    def error(p):
        return abs(p['effect'] - target) / target

    lo = 0.
    for hi_point in filter(valid, sweep):
        if hi_point['effect'] >= target:
            break
        lo = hi_point['alpha']
    hi, best = hi_point['alpha'], hi_point
    for _ in range(max_bisect):
        if error(best) <= match_tol:
            break
        mid = (lo + hi) / 2
        point = evaluate_one(mid)
        if point['effect'] < target:
            lo = mid
        else:
            hi = mid
        if valid(point) and error(point) < error(best):
            best = point
    return {**best, 'matched': error(best) <= match_tol}


def calibrate(model, tokenizer, model_path, items, submodules, steer_layer_idx, vector, schemes, alpha_grid, target_frac, validity_tol, batch_size, match_tol=0.05, max_bisect=10):
    """
    For each scheme, sweep alpha on the validation set and keep alphas whose format validity stays within
    validity_tol of the unsteered model. The target effect is target_frac times the weakest scheme's
    maximum valid effect, not counting schemes without a positive one, which are skipped. Each scheme's alpha is found by bisecting the first grid interval that reaches
    the target, until the measured effect is within match_tol (relative) of it.
    """
    def evaluate(configs):
        res = run_grid(model, tokenizer, model_path, items, submodules, steer_layer_idx, vector, configs, ['none'], batch_size)
        base_metric, base_top1 = res['base']['metric'], res['base']['top1']
        points = [{
            'alpha': a,
            'effect': (res[(s, a, 'none')]['metric'] - base_metric).mean().item(),
            'validity': is_valid(res[(s, a, 'none')]['top1'], items, base_top1).mean().item(),
        } for s, a in configs]
        return points, is_valid(base_top1, items, base_top1).mean().item()

    configs = [(s, a) for s in schemes for a in sorted(alpha_grid)]
    points, base_validity = evaluate(configs)
    # validity is judged relative to the unsteered model, so at 0 every alpha would pass
    if base_validity < 0.5:
        message = (f'the unsteered top-1 token is an expected answer token for only {base_validity:.0%} of '
                   'validation items; check the prompt format and target_ids for this model')
        if base_validity == 0:
            raise RuntimeError(message)
        print(f'WARNING: {message}')
    sweep = {s: [] for s in schemes}
    for (s, _), p in zip(configs, points):
        sweep[s].append(p)

    def valid(p):
        return p['validity'] >= validity_tol * base_validity

    max_effect = {s: max([p['effect'] for p in sweep[s] if valid(p)], default=0.) for s in schemes}
    # a scheme that cannot be steered is left out rather than stopping the others
    skipped = {s: 'no valid alpha with a positive effect' for s in schemes if max_effect[s] <= 0}
    for s, reason in skipped.items():
        print(f'WARNING: skipping scheme {s}: {reason}; widen --alpha_grid. sweep: {sweep[s]}')
    usable = [s for s in schemes if s not in skipped]
    if not usable:
        raise RuntimeError(f'no scheme has a valid alpha with a positive effect. sweep: {sweep}')
    target = target_frac * min(max_effect[s] for s in usable)

    alphas, achieved = {}, {}
    for s in usable:
        best = match_alpha(sweep[s], target, valid, lambda a: evaluate([(s, a)])[0][0], match_tol, max_bisect)
        alphas[s] = best['alpha']
        achieved[s] = best
        if not best['matched']:
            print(f"WARNING: scheme {s} reaches effect {best['effect']:.3f}, not within {match_tol:.0%} of target {target:.3f}")

    return {
        'target_effect': target,
        'max_effect': max_effect,
        'skipped': skipped,
        'base_validity': base_validity,
        'alphas': alphas,
        'achieved': achieved,
        'sweep': sweep,
    }


def filter_closed_book(model, tokenizer, model_path, items, n, batch_size):
    """Keep NQ-Swap items whose original answer the model produces without context."""
    keep = []
    for batch in batched(items, batch_size):
        inputs, _ = format_input(tokenizer, model_path, [it['closed_book'] for it in batch])
        with t.no_grad(), model.trace(inputs):
            logits = model.lm_head.output[:, -1].save()
        top1 = _value(logits).argmax(dim=-1).cpu()
        keep += [it for it, tok in zip(batch, top1.tolist()) if tok == it['target_ids'][0]]
        if len(keep) >= n:
            break
    keep = keep[:n]
    print(f'closed-book filter kept {len(keep)} of {n} requested items')
    if not keep:
        raise RuntimeError('closed-book filter kept no items')
    return keep

def compute_dim_vector(model, tokenizer, model_path, submodules, steer_layer_idx, pos_contents, neg_contents, batch_size):
    """Difference in means of the residual stream entering steer_layer_idx, at the last token."""
    means = []
    for contents in [pos_contents, neg_contents]:
        total = None
        for batch in batched(contents, batch_size):
            inputs, _ = format_input(tokenizer, model_path, batch)
            with t.no_grad(), model.trace(inputs):
                act = submodules.resids[steer_layer_idx - 1].get_out_activation()[:, -1].save()
            s = _value(act).cpu().double().sum(dim=0)
            total = s if total is None else total + s
        means.append(total / len(contents))
    return (means[0] - means[1]).float()

def get_vector(model, tokenizer, model_path, submodules, concept, layer, contrast_pairs, save_dir, batch_size):
    if concept == 'refusal':
        layer, pos = dim_layer_pos_dict[model_path][layer]
        vector, coeff, steer_layer_idx = load_steering_vector('refusal', model_path, {'harm_flag': False}, pos, layer)
        return vector.float() * coeff, steer_layer_idx
    n_train = len(contrast_pairs[0])
    path = os.path.join(save_dir, f'direction_layer{layer}_n{n_train}{vector_tag(concept, model_path)}.pt')
    if os.path.exists(path):
        data = t.load(path)
        return data['direction'], data['layer']
    vector = compute_dim_vector(model, tokenizer, model_path, submodules, layer, *contrast_pairs, batch_size)
    t.save({'direction': vector, 'layer': layer}, path)
    print(f'saved vector with norm {vector.norm():.2f} to {path}')
    return vector, layer


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='google/gemma-2-2b-it')
    parser.add_argument('--concept', type=str, choices=CONCEPTS, required=True)
    parser.add_argument('--layer', type=int, default=None)
    parser.add_argument('--stage', type=str, default='all', choices=['calibrate', 'run', 'all'])
    parser.add_argument('--schemes', type=str, nargs='+', choices=SCHEMES, default=SCHEMES)
    parser.add_argument('--conditions', type=str, nargs='+', choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument('--alpha_grid', type=float, nargs='+', default=[0.25, 0.5, 1, 2, 4, 8, 16, 32])
    parser.add_argument('--target_frac', type=float, default=0.8)
    parser.add_argument('--validity_tol', type=float, default=0.9)
    parser.add_argument('--match_tol', type=float, default=0.05)
    parser.add_argument('--n_train', type=int, default=128)
    parser.add_argument('--n_val', type=int, default=32)
    parser.add_argument('--n_test', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=None, help='default: 8, or 1 for nq_swap')
    args = parser.parse_args()
    if not 0 < args.target_frac <= 1:
        parser.error('--target_frac must be in (0, 1]')
    if args.batch_size is None:
        args.batch_size = default_batch_size(args.concept)
    set_seeds()

    model_path = args.model_path
    layer = args.layer if args.layer is not None else dim_layer_map[model_path]
    save_dir = f"position_steering/{model_path.split('/')[-1]}/{args.concept}"
    os.makedirs(save_dir, exist_ok=True)

    # torch_dtype rather than dtype: transformers < 4.56 rejects dtype
    model = LanguageModel(model_path, dispatch=True, torch_dtype=t.bfloat16, device_map='auto', attn_implementation='eager')
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    submodules = load_submodules(model, True)

    contrast_pairs, val_items, test_items = load_concept_data(
        args.concept, tokenizer, model_path, args.n_train, args.n_val, args.n_test
    )
    if args.concept == 'nq_swap':
        val_items = filter_closed_book(model, tokenizer, model_path, val_items, args.n_val, args.batch_size)
        test_items = filter_closed_book(model, tokenizer, model_path, test_items, args.n_test, args.batch_size)

    vector, steer_layer_idx = get_vector(
        model, tokenizer, model_path, submodules, args.concept, layer, contrast_pairs, save_dir, args.batch_size
    )
    print(f'{args.concept}: vector norm {vector.norm():.2f} at layer {steer_layer_idx}, '
          f'{len(val_items)} val / {len(test_items)} test items')

    calib_path = os.path.join(save_dir, 'calibration.json')
    if args.stage in ['calibrate', 'all']:
        calib = calibrate(
            model, tokenizer, model_path, val_items, submodules, steer_layer_idx, vector,
            args.schemes, args.alpha_grid, args.target_frac, args.validity_tol, args.batch_size, args.match_tol
        )
        calib |= {'steer_layer_idx': steer_layer_idx, 'vector_norm': vector.norm().item()}
        with open(calib_path, 'w') as f:
            json.dump(calib, f, indent=4)
        print(f"target effect {calib['target_effect']:.3f}, alphas {calib['alphas']}")

    if args.stage in ['run', 'all']:
        with open(calib_path, 'r') as f:
            calib = json.load(f)
        # alphas are only meaningful for the layer and vector they were calibrated on
        assert calib['steer_layer_idx'] == steer_layer_idx and math.isclose(calib['vector_norm'], vector.norm().item(), rel_tol=1e-5), \
            f'{calib_path} was calibrated for a different layer or vector; rerun with --stage calibrate'
        alphas = calib['alphas']
        uncalibrated = [s for s in args.schemes if s not in alphas and s not in calib.get('skipped', {})]
        assert not uncalibrated, f'{calib_path} has no alpha for {uncalibrated}; rerun with --stage calibrate'
        configs = [(s, alphas[s]) for s in args.schemes if s in alphas]
        res = run_grid(
            model, tokenizer, model_path, test_items, submodules, steer_layer_idx, vector,
            configs, args.conditions, args.batch_size, gains=True
        )
        save_dict = {
            'base': res['base'],
            'schemes': {
                s: {
                    'alpha': a,
                    'conditions': {c: res[(s, a, c)] for c in args.conditions},
                    'gains': res['gains'].get((s, a)),
                }
                for s, a in configs
            },
            'single_pos': t.tensor([it['single_pos'] for it in test_items]),
            'steer_layer_idx': steer_layer_idx,
            'vector_norm': vector.norm().item(),
        }
        t.save(save_dict, os.path.join(save_dir, 'results.pt'))
        with open(os.path.join(save_dir, 'config.json'), 'w') as f:
            extra = {'sycophancy_prefill': sycophancy_prefill(model_path)} if args.concept == 'sycophancy' else {}
            json.dump(vars(args) | extra | {'layer': steer_layer_idx, 'n_val': len(val_items), 'n_test': len(test_items)}, f, indent=4)
        print(f'saved results to {save_dir}')
