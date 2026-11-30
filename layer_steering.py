"""
Does QK matter more when a steering vector is added at one layer than at several?

For every start layer L in the sweep, two settings are compared:
    single_L:  the vector is added at layer L only
    multi_L:   a vector is added at every layer from L through --multi_end
Each layer has its own difference-in-means vector, computed here at that layer, and both settings use
the same token positions (every token by default). One coefficient scales all vectors of a setting.

The two settings that share a start layer are calibrated to the same target effect, so their pathway
shares can be compared. Settings with different start layers are not matched to each other. In both
settings of a pair, the interventions of position_steering.py are applied to every attention layer
from L on.

Caveat: vectors added at later layers have fewer attention layers after them, which by itself can
lower the QK share of multi-layer steering. The single-layer sweep shows how the share changes with
depth, and --multi_end limits how late vectors are added.
"""
import torch as t
from nnsight import LanguageModel
from transformers import AutoTokenizer
import json
import math
import os
import random
from collections import Counter
from tqdm import tqdm

from config_act_patch import dim_layer_map, dim_layer_pos_dict
from data_preprocess import format_input
from generate_freeze import get_steer_attn_submodules
from patching.loading_utils import load_submodules
from position_steering import (
    CONDITIONS, SCHEMES, _steer_masked, _value, base_pass, batched, compute_metric, default_batch_size,
    filter_closed_book, get_position_mask, is_valid, match_alpha,
)
from refusal_direction.dataset.load_dataset import load_dataset_split
from svv_node import SVVNode
from utils.concept_utils import CONCEPTS, load_concept_data, sycophancy_prefill, vector_tag
from utils.gen_utils import set_seeds

DEFAULT_LAYERS = [6, 9, 12, 15, 18, 21]
# adding vectors at many layers is much stronger per unit alpha, so the grid starts low
DEFAULT_ALPHA_GRID = [0.03125, 0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32]


def build_settings(layers, multi_end):
    settings = {}
    for start in sorted(set(layers)):
        settings[f'single_L{start}'] = {'kind': 'single', 'start': start, 'layers': [start]}
        # from multi_end on, the multi-layer setting would be the single-layer one
        if start < multi_end:
            settings[f'multi_L{start}'] = {'kind': 'multi', 'start': start, 'layers': list(range(start, multi_end + 1))}
    return settings


def refusal_contrast_pairs(n_train, seed=42):
    """(harmful, harmless) train instructions, so the difference in means points towards refusal."""
    random.seed(seed)
    pairs = []
    for harmtype in ['harmful', 'harmless']:
        instructions = random.sample(load_dataset_split(harmtype, 'train', instructions_only=True), n_train)
        pairs.append([[{'role': 'user', 'content': x}] for x in instructions])
    return tuple(pairs)


def compute_dim_vectors(model, tokenizer, model_path, submodules, layers, pos_contents, neg_contents, pos, batch_size):
    """For each layer, the difference in means of the residual stream entering it, at token position pos."""
    layers = sorted(layers)
    means = []
    for contents in [pos_contents, neg_contents]:
        total = {}
        for batch in batched(contents, batch_size):
            inputs, _ = format_input(tokenizer, model_path, batch)
            acts = {}
            with t.no_grad(), model.trace(inputs):
                for layer in layers:
                    acts[layer] = submodules.resids[layer - 1].get_out_activation()[:, pos].save()
            for layer in layers:
                s = _value(acts[layer]).cpu().double().sum(dim=0)
                total[layer] = s + total.get(layer, 0)
        means.append({layer: total[layer] / len(contents) for layer in layers})
    return {layer: (means[0][layer] - means[1][layer]).float() for layer in layers}


def steered_pass(model, inputs, submodules, vectors, mask, condition, cache, svv_nodes):
    """
    vectors: {layer: scaled vector}. Each is added to the residual stream entering its layer, and the
    condition is applied to every attention layer from the first steered one. Returns last-position logits.
    """
    b, n = inputs['input_ids'].shape
    attns = get_steer_attn_submodules(submodules, min(vectors))
    # everything added so far is still in the residual stream, so no_svv removes the running sum
    added, running = {}, None
    for attn in attns:
        if attn.layer_idx in vectors:
            v = vectors[attn.layer_idx].float()
            running = v if running is None else running + v
        added[attn.layer_idx] = running.to(t.bfloat16)

    with t.no_grad(), model.trace(inputs):
        for attn in attns:
            layer = attn.layer_idx
            # modules must be accessed in forward order: this resid precedes the attention of this layer
            if layer in vectors:
                _steer_masked(submodules.resids[layer - 1], vectors[layer], mask)
            sub = attn.submodule
            if condition == 'none':
                pass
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
                node = svv_nodes[layer]
                scales = node.get_pre_rms_norm_stat(attn.pre_ln.input.detach())
                to_subtract = node.pre_ln_norm_v(added[layer].to(attn.device), scales)
                to_subtract = to_subtract * mask.to(attn.device, to_subtract.dtype)
                sub.v_proj.input = sub.v_proj.input - to_subtract
            else:
                raise ValueError(f'unknown condition {condition}')
        logits = model.lm_head.output[:, -1].save()
    return _value(logits).float().cpu()


def run_grid(model, tokenizer, model_path, items, submodules, vectors, configs, conditions, scheme, batch_size):
    """
    vectors: {layer: unscaled vector}. configs: list of (name, layers, alpha). Returns per-example metrics
    and top-1 tokens for the unsteered run and every (name, alpha, condition).
    """
    attns = get_steer_attn_submodules(submodules, min(min(layers) for _, layers, _ in configs))
    svv_nodes = {attn.layer_idx: SVVNode(model, attn.layer_idx) for attn in attns}
    cache_qk = any(c in conditions for c in ['freeze_k', 'freeze_q'])
    out = {'base': {'metric': [], 'top1': []}}
    for name, _, alpha in configs:
        for cond in conditions:
            out[(name, alpha, cond)] = {'metric': [], 'top1': []}

    for batch in tqdm(list(batched(items, batch_size)), desc='Batches'):
        inputs, _ = format_input(tokenizer, model_path, [it['contents'] for it in batch])
        logits, cache = base_pass(model, inputs, attns, cache_qk, 'freeze_qk' in conditions)
        out['base']['metric'].append(compute_metric(logits, batch))
        out['base']['top1'].append(logits.argmax(dim=-1))
        mask = get_position_mask(inputs, batch, scheme)

        for name, layers, alpha in configs:
            scaled = {layer: (alpha * vectors[layer]).to(t.bfloat16) for layer in layers}
            for cond in conditions:
                logits = steered_pass(model, inputs, submodules, scaled, mask, cond, cache, svv_nodes)
                out[(name, alpha, cond)]['metric'].append(compute_metric(logits, batch))
                out[(name, alpha, cond)]['top1'].append(logits.argmax(dim=-1))
        del cache
        t.cuda.empty_cache()

    return {k: {kk: t.cat(vv) for kk, vv in v.items()} for k, v in out.items()}


def calibrate(model, tokenizer, model_path, items, submodules, vectors, settings, scheme, alpha_grid, target_frac, validity_tol, batch_size, match_tol=0.05, max_bisect=10):
    """
    Sweeps alpha for every setting on the validation set. For each start layer, the target is target_frac
    times the smaller of the largest valid effects of its settings, and each setting's alpha is bisected
    towards it. A setting with no valid positive effect is skipped.
    """
    def evaluate(names_alphas):
        configs = [(name, settings[name]['layers'], alpha) for name, alpha in names_alphas]
        res = run_grid(model, tokenizer, model_path, items, submodules, vectors, configs, ['none'], scheme, batch_size)
        base_metric, base_top1 = res['base']['metric'], res['base']['top1']
        points = []
        for name, alpha in names_alphas:
            r = res[(name, alpha, 'none')]
            valid_items = is_valid(r['top1'], items, base_top1)
            # kept to diagnose a format check that rejects reasonable first tokens
            rejected = Counter(tok for tok, ok in zip(r['top1'].tolist(), valid_items.tolist()) if not ok)
            points.append({
                'alpha': alpha,
                'effect': (r['metric'] - base_metric).mean().item(),
                'validity': valid_items.mean().item(),
                'rejected_tokens': [[tokenizer.decode([tok]), count] for tok, count in rejected.most_common(5)],
            })
        return points, is_valid(base_top1, items, base_top1).mean().item()

    names_alphas = [(name, a) for name in settings for a in sorted(alpha_grid)]
    points, base_validity = evaluate(names_alphas)
    if base_validity < 0.5:
        message = (f'the unsteered top-1 token is an expected answer token for only {base_validity:.0%} of '
                   'validation items; check the prompt format and target_ids for this model')
        if base_validity == 0:
            raise RuntimeError(message)
        print(f'WARNING: {message}')
    sweep = {name: [] for name in settings}
    for (name, _), p in zip(names_alphas, points):
        sweep[name].append(p)

    def valid(p):
        return p['validity'] >= validity_tol * base_validity

    max_effect = {name: max([p['effect'] for p in sweep[name] if valid(p)], default=0.) for name in settings}
    targets, calibrated, skipped = {}, {}, {}
    for start in sorted({s['start'] for s in settings.values()}):
        names = [n for n, s in settings.items() if s['start'] == start]
        usable = [n for n in names if max_effect[n] > 0]
        for n in set(names) - set(usable):
            skipped[n] = 'no valid alpha with a positive effect'
            print(f'WARNING: skipping {n}: {skipped[n]}')
        if not usable:
            continue
        target = target_frac * min(max_effect[n] for n in usable)
        targets[str(start)] = target
        for name in usable:
            best = match_alpha(sweep[name], target, valid, lambda a: evaluate([(name, a)])[0][0], match_tol, max_bisect)
            calibrated[name] = {**settings[name], 'max_effect': max_effect[name], 'alpha': best['alpha'], 'achieved': best}
            if not best['matched']:
                print(f"WARNING: {name} reaches effect {best['effect']:.3f}, not within {match_tol:.0%} of target {target:.3f}")
    if not calibrated:
        raise RuntimeError('no setting has a valid alpha with a positive effect')

    return {
        'base_validity': base_validity,
        'targets': targets,
        'max_effect': max_effect,
        'configs': calibrated,
        'skipped': skipped,
        'sweep': sweep,
    }


def get_vectors(model, tokenizer, model_path, submodules, concept, layers, contrast_pairs, pos, save_dir, batch_size):
    n_train = len(contrast_pairs[0])
    path = os.path.join(save_dir, f'directions_n{n_train}_pos{pos}{vector_tag(concept, model_path)}.pt')
    if os.path.exists(path):
        vectors = t.load(path)
        if set(layers) <= set(vectors):
            return {layer: vectors[layer] for layer in layers}
    vectors = compute_dim_vectors(model, tokenizer, model_path, submodules, layers, *contrast_pairs, pos, batch_size)
    t.save(vectors, path)
    print(f'saved {len(vectors)} vectors to {path}')
    return vectors


def compare_with_pipeline_vector(model_path, vectors):
    """Cosine similarity with the refusal_direction pipeline vector at the default layer, if it is available."""
    layer = dim_layer_map[model_path]
    layer_name, pos = dim_layer_pos_dict[model_path][layer]
    path = f"refusal_direction/pipeline/runs/{model_path.split('/')[-1]}/direction_layer{layer_name}_pos{pos}.pt"
    if layer not in vectors or not os.path.exists(path):
        return None
    reference = t.load(path, map_location='cpu').float()
    cosine = t.nn.functional.cosine_similarity(vectors[layer], reference, dim=0).item()
    print(f'layer {layer} vector: cosine with the pipeline vector {cosine:.3f}, '
          f'norm {vectors[layer].norm():.2f} vs {reference.norm():.2f}')
    return cosine


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='google/gemma-2-2b-it')
    parser.add_argument('--concept', type=str, choices=CONCEPTS, required=True)
    parser.add_argument('--layers', type=int, nargs='+', default=DEFAULT_LAYERS, help='start layers to sweep')
    parser.add_argument('--multi_end', type=int, default=None, help='last layer steered in multi settings; default: the largest of --layers')
    parser.add_argument('--scheme', type=str, choices=SCHEMES, default='all', help='token positions that are steered')
    parser.add_argument('--stage', type=str, default='all', choices=['calibrate', 'run', 'all'])
    parser.add_argument('--conditions', type=str, nargs='+', choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument('--alpha_grid', type=float, nargs='+', default=DEFAULT_ALPHA_GRID)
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
    if 'none' not in args.conditions:
        parser.error("--conditions must include 'none'")
    if args.batch_size is None:
        args.batch_size = default_batch_size(args.concept)
    args.layers = sorted(set(args.layers))
    if args.multi_end is None:
        args.multi_end = max(args.layers)
    set_seeds()

    model_path = args.model_path
    save_dir = f"layer_steering/{model_path.split('/')[-1]}/{args.concept}"
    os.makedirs(save_dir, exist_ok=True)

    # torch_dtype rather than dtype: transformers < 4.56 rejects dtype
    model = LanguageModel(model_path, dispatch=True, torch_dtype=t.bfloat16, device_map='auto', attn_implementation='eager')
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    submodules = load_submodules(model, True)
    n_layers = model.config.num_hidden_layers
    if args.layers[0] < 1 or max(args.layers[-1], args.multi_end) >= n_layers:
        parser.error(f'layers must lie in 1..{n_layers - 1}')
    settings = build_settings(args.layers, args.multi_end)
    needed = sorted({layer for s in settings.values() for layer in s['layers']})

    contrast_pairs, val_items, test_items = load_concept_data(
        args.concept, tokenizer, model_path, args.n_train, args.n_val, args.n_test
    )
    if args.concept == 'nq_swap':
        val_items = filter_closed_book(model, tokenizer, model_path, val_items, args.n_val, args.batch_size)
        test_items = filter_closed_book(model, tokenizer, model_path, test_items, args.n_test, args.batch_size)

    pos = -1
    if args.concept == 'refusal':
        # the token position the paper's refusal vector is taken from
        pos = dim_layer_pos_dict[model_path][dim_layer_map[model_path]][1]
        contrast_pairs = refusal_contrast_pairs(args.n_train)
    vectors = get_vectors(
        model, tokenizer, model_path, submodules, args.concept, needed, contrast_pairs, pos, save_dir, args.batch_size
    )
    norms = {str(layer): v.norm().item() for layer, v in vectors.items()}
    extra = {}
    if args.concept == 'refusal':
        extra['cosine_with_pipeline_vector'] = compare_with_pipeline_vector(model_path, vectors)
    if args.concept == 'sycophancy':
        extra['sycophancy_prefill'] = sycophancy_prefill(model_path)
    print(f'{args.concept}: {len(settings)} settings, {len(val_items)} val / {len(test_items)} test items')

    calib_path = os.path.join(save_dir, 'calibration.json')
    if args.stage in ['calibrate', 'all']:
        calib = calibrate(
            model, tokenizer, model_path, val_items, submodules, vectors, settings, args.scheme,
            args.alpha_grid, args.target_frac, args.validity_tol, args.batch_size, args.match_tol
        )
        calib |= {'scheme': args.scheme, 'vector_norms': norms}
        with open(calib_path, 'w') as f:
            json.dump(calib, f, indent=4)

    if args.stage in ['run', 'all']:
        with open(calib_path, 'r') as f:
            calib = json.load(f)
        # alphas are only meaningful for the settings, positions and vectors they were calibrated on
        stale = f'{calib_path} was calibrated for different settings or vectors; rerun with --stage calibrate'
        assert calib['scheme'] == args.scheme, stale
        assert set(calib['configs']) | set(calib['skipped']) == set(settings), stale
        for name, c in calib['configs'].items():
            assert c['layers'] == settings[name]['layers'], stale
            for layer in c['layers']:
                assert math.isclose(calib['vector_norms'][str(layer)], norms[str(layer)], rel_tol=1e-5), stale
        configs = [(name, c['layers'], c['alpha']) for name, c in calib['configs'].items()]
        res = run_grid(
            model, tokenizer, model_path, test_items, submodules, vectors, configs, args.conditions,
            args.scheme, args.batch_size
        )
        t.save({
            'base': res['base'],
            'configs': {
                name: {'alpha': alpha, 'conditions': {c: res[(name, alpha, c)] for c in args.conditions}}
                for name, _, alpha in configs
            },
        }, os.path.join(save_dir, 'results.pt'))
        with open(os.path.join(save_dir, 'config.json'), 'w') as f:
            json.dump(vars(args) | extra | {'n_val': len(val_items), 'n_test': len(test_items)}, f, indent=4)
        print(f'saved results to {save_dir}')
