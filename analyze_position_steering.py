"""
Analysis of position_steering.py results.

Pathway share: the fraction of the steering effect removed by an intervention,
    share = 1 - mean(metric_condition - metric_base) / mean(metric_none - metric_base).
It can be negative (the intervention increases the effect) or exceed 1 (the effect changes sign).
Confidence intervals come from a paired bootstrap: every resample uses the same test items for all
schemes and conditions.

Hypotheses, each tested one-sided (the difference is > 0):
    H1: freezing attention patterns removes more of the effect under 'single' than under 'all'
    H2: freezing attention patterns removes more of the effect under 'single' than under 'last'
    H3: the steering gain shifts more with attention (larger r) under 'single' than under 'all'
p-values are Holm-corrected over all tests across the analyzed concepts.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch as t

# colors follow the scheme, so they stay fixed when only a subset of schemes is run
SCHEME_COLORS = {'all': '#257de0', 'single': '#f47230', 'last': '#00b894'}
HYPOTHESES = [
    ('H1', 'share removed by freeze_qk: single - all', 'share', 'single', 'all'),
    ('H2', 'share removed by freeze_qk: single - last', 'share', 'single', 'last'),
    ('H3', 'median gain shift r: single - all', 'r', 'single', 'all'),
]


def summarize(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {'estimate': float(point), 'ci_low': float(lo), 'ci_high': float(hi)}


def holm(p_values):
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted.tolist()


def analyze_concept(concept_dir, n_boot, rng):
    results = t.load(os.path.join(concept_dir, 'results.pt'), map_location='cpu')
    with open(os.path.join(concept_dir, 'calibration.json'), 'r') as f:
        calib = json.load(f)

    base = results['base']['metric'].double().numpy()
    n = len(base)
    idx = rng.integers(0, n, size=(n_boot, n))  # shared by every scheme and condition

    out = {'n_test': n, 'target_effect': calib['target_effect'], 'schemes': {}}
    samples = {'share': {}, 'r': {}}
    for scheme, data in results['schemes'].items():
        if 'none' not in data['conditions']:
            raise ValueError("the analysis needs the 'none' condition")
        effects = {c: v['metric'].double().numpy() - base for c, v in data['conditions'].items()}
        full_boot = effects['none'][idx].mean(axis=1)
        full = summarize(effects['none'].mean(), full_boot)
        entry = {
            'alpha': data['alpha'],
            'calibration_matched': calib.get('achieved', {}).get(scheme, {}).get('matched'),
            'effect': full,
            # a share is a ratio to the full effect, so it is meaningless if that effect may be zero
            'reliable': full['ci_low'] > 0,
            'shares': {},
        }
        for condition, effect in effects.items():
            if condition == 'none' or not entry['reliable']:
                continue
            point = 1 - effect.mean() / effects['none'].mean()
            # a resample with exactly zero full effect gives inf; percentiles tolerate the rare case
            with np.errstate(divide='ignore', invalid='ignore'):
                boot = 1 - effect[idx].mean(axis=1) / full_boot
            entry['shares'][condition] = summarize(point, boot)
            if condition == 'freeze_qk':
                samples['share'][scheme] = (point, boot)

        gains = data['gains']
        # one value per example: median over layers and heads
        r = np.median(gains['r'].double().numpy().reshape(n, -1), axis=1)
        samples['r'][scheme] = (r.mean(), r[idx].mean(axis=1))
        entry['r'] = summarize(*samples['r'][scheme])
        for stat in ['mass_steer', 'mass_base', 'c_range', 'c_range_no_bos']:
            entry[stat] = gains[stat].double().mean().item()
        out['schemes'][scheme] = entry

    out['tests'] = {}
    for name, description, kind, a, b in HYPOTHESES:
        if a not in samples[kind] or b not in samples[kind]:
            print(f'skipping {name}: needs {kind} for schemes {a} and {b}')
            continue
        diff = samples[kind][a][0] - samples[kind][b][0]
        boot = samples[kind][a][1] - samples[kind][b][1]
        out['tests'][name] = {
            'description': description,
            # comparisons between schemes assume their effects were matched
            'calibration_matched': all(out['schemes'][s]['calibration_matched'] for s in (a, b)),
            **summarize(diff, boot),
            'p_one_sided': float((1 + (boot <= 0).sum()) / (1 + len(boot))),
        }
    return out


def print_report(report):
    for concept, res in report.items():
        print(f"\n=== {concept} (n={res['n_test']}, target effect {res['target_effect']:.3f}) ===")
        for scheme, s in res['schemes'].items():
            e = s['effect']
            print(f"  {scheme:<7} alpha {s['alpha']:7.3f} | test effect {e['estimate']:7.3f} "
                  f"[{e['ci_low']:.3f}, {e['ci_high']:.3f}] | r {s['r']['estimate']:.4f}")
            if s['calibration_matched'] is False:
                print('          WARNING: calibration did not reach the target effect')
            if not s['reliable']:
                print('          WARNING: effect CI is not above 0, so no shares are reported')
            for condition, v in s['shares'].items():
                print(f"      {condition:<10} share removed {v['estimate']:7.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}]")
        for name, v in res['tests'].items():
            print(f"  {name} {v['description']}: {v['estimate']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}] "
                  f"p={v['p_one_sided']:.4g} (Holm {v['p_holm']:.4g})")
            if not v['calibration_matched']:
                print('      WARNING: these schemes were not matched in effect size')


def plot_shares(report, path):
    fig, axes = plt.subplots(len(report), 1, figsize=(8, 3.2 * len(report)), squeeze=False)
    for ax, (concept, res) in zip(axes[:, 0], report.items()):
        schemes = list(res['schemes'])
        conditions = list(dict.fromkeys(c for s in res['schemes'].values() for c in s['shares']))
        width = 0.8 / len(schemes)
        x = np.arange(len(conditions))
        for i, scheme in enumerate(schemes):
            entry = res['schemes'][scheme]
            missing = {'estimate': np.nan, 'ci_low': np.nan, 'ci_high': np.nan}
            values = [entry['shares'].get(c, missing) for c in conditions]
            heights = np.array([v['estimate'] for v in values])
            errors = np.abs(np.array([[v['ci_low'], v['ci_high']] for v in values]).T - heights)
            ax.bar(
                x + (i - (len(schemes) - 1) / 2) * width, heights, width, yerr=errors,
                label=scheme if entry['reliable'] else f'{scheme} (no reliable effect)',
                color=SCHEME_COLORS[scheme], edgecolor='white', linewidth=1.5,
                error_kw={'elinewidth': 1, 'capsize': 3, 'ecolor': '#191919'},
            )
        ax.axhline(0, color='#666666', linewidth=0.8)
        ax.set_xticks(x, conditions)
        ax.set_title(concept, loc='left')
        ax.set_ylabel('share of effect removed')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#efefef')
        ax.set_axisbelow(True)
        ax.legend(title='scheme', frameon=False, bbox_to_anchor=(1.01, 1), loc='upper left')
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='google/gemma-2-2b-it')
    parser.add_argument('--concepts', type=str, nargs='+', required=True)
    parser.add_argument('--n_boot', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    model_dir = f"position_steering/{args.model_path.split('/')[-1]}"
    rng = np.random.default_rng(args.seed)
    report = {c: analyze_concept(os.path.join(model_dir, c), args.n_boot, rng) for c in args.concepts}

    tests = [test for res in report.values() for test in res['tests'].values()]
    for test, p in zip(tests, holm([test['p_one_sided'] for test in tests])):
        test['p_holm'] = p

    print_report(report)
    with open(os.path.join(model_dir, 'analysis.json'), 'w') as f:
        json.dump(report, f, indent=4)
    if any(s['shares'] for res in report.values() for s in res['schemes'].values()):
        plot_shares(report, os.path.join(model_dir, 'pathway_shares.png'))
    print(f'\nsaved analysis to {model_dir}')
