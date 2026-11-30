"""
Analysis of layer_steering.py results.

Pathway share, as in analyze_position_steering.py: the fraction of the steering effect removed by an
intervention, 1 - mean(metric_condition - metric_base) / mean(metric_none - metric_base), with paired
bootstrap confidence intervals over test items.

Hypothesis, tested one-sided for every start layer L:
    H_L: freezing attention patterns removes more of the effect under single_L than under multi_L
p-values are Holm-corrected over all start layers of all analyzed concepts. The reported interval is
two-sided, so a difference in the other direction is visible too.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch as t

from analyze_position_steering import holm, summarize

# colors differ from the position-scheme figure, whose colors stand for token positions
KIND_COLORS = {'single': '#f47230', 'multi': '#6a4ce2'}
KIND_LABELS = {'single': 'one layer (L)', 'multi': 'every layer from L'}


def analyze_concept(concept_dir, n_boot, rng):
    results = t.load(os.path.join(concept_dir, 'results.pt'), map_location='cpu')
    with open(os.path.join(concept_dir, 'calibration.json'), 'r') as f:
        calib = json.load(f)

    base = results['base']['metric'].double().numpy()
    n = len(base)
    idx = rng.integers(0, n, size=(n_boot, n))  # shared by every setting and condition

    out = {'n_test': n, 'scheme': calib['scheme'], 'skipped': calib['skipped'], 'settings': {}, 'tests': {}}
    qk_samples = {}
    for name, data in results['configs'].items():
        c = calib['configs'][name]
        effects = {k: v['metric'].double().numpy() - base for k, v in data['conditions'].items()}
        full_boot = effects['none'][idx].mean(axis=1)
        full = summarize(effects['none'].mean(), full_boot)
        entry = {
            'kind': c['kind'], 'start': c['start'], 'layers': c['layers'], 'alpha': data['alpha'],
            'target_effect': calib['targets'][str(c['start'])],
            'max_valid_val_effect': c['max_effect'],
            'calibration_matched': c['achieved']['matched'],
            'effect': full,
            # a share is a ratio to the full effect, so it is meaningless if that effect may be zero
            'reliable': full['ci_low'] > 0,
            'shares': {},
        }
        for condition, effect in effects.items():
            if condition == 'none' or not entry['reliable']:
                continue
            point = 1 - effect.mean() / effects['none'].mean()
            with np.errstate(divide='ignore', invalid='ignore'):
                boot = 1 - effect[idx].mean(axis=1) / full_boot
            entry['shares'][condition] = summarize(point, boot)
            if condition == 'freeze_qk':
                qk_samples[(c['kind'], c['start'])] = (point, boot)
        out['settings'][name] = entry

    for start in sorted({s for _, s in qk_samples}):
        if ('single', start) not in qk_samples or ('multi', start) not in qk_samples:
            continue
        single, multi = qk_samples[('single', start)], qk_samples[('multi', start)]
        boot = single[1] - multi[1]
        out['tests'][str(start)] = {
            'description': f'share removed by freeze_qk: single_L{start} - multi_L{start}',
            'calibration_matched': all(out['settings'][f'{k}_L{start}']['calibration_matched'] for k in KIND_COLORS),
            # matching is done on validation items, so check how close the effects are on test items
            'test_effects': {k: out['settings'][f'{k}_L{start}']['effect']['estimate'] for k in KIND_COLORS},
            **summarize(single[0] - multi[0], boot),
            'p_one_sided': float((1 + (boot <= 0).sum()) / (1 + len(boot))),
        }
    return out


def print_report(report):
    for concept, res in report.items():
        print(f"\n=== {concept} (n={res['n_test']}, positions: {res['scheme']}) ===")
        for name, s in sorted(res['settings'].items(), key=lambda kv: (kv[1]['start'], kv[1]['kind'] != 'single')):
            e = s['effect']
            print(f"  {name:<11} alpha {s['alpha']:8.4f} | target {s['target_effect']:7.3f} | test effect "
                  f"{e['estimate']:7.3f} [{e['ci_low']:.3f}, {e['ci_high']:.3f}]")
            if not s['calibration_matched']:
                print('              WARNING: calibration did not reach the target effect')
            if not s['reliable']:
                print('              WARNING: effect CI is not above 0, so no shares are reported')
            for condition, v in s['shares'].items():
                print(f"      {condition:<10} share removed {v['estimate']:7.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}]")
        for name, reason in res['skipped'].items():
            print(f'  {name} skipped: {reason}')
        for v in res['tests'].values():
            print(f"  {v['description']}: {v['estimate']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}] "
                  f"p={v['p_one_sided']:.4g} (Holm {v['p_holm']:.4g})")
            print(f"      test effects: single {v['test_effects']['single']:.3f}, multi {v['test_effects']['multi']:.3f}")
            if not v['calibration_matched']:
                print('      WARNING: this pair was not matched in effect size')


def plot_layers(report, path):
    panels = [('max_valid_val_effect', 'largest valid validation effect'),
              ('freeze_qk', 'share removed: freeze_qk'),
              ('no_svv', 'share removed: no_svv')]
    fig, axes = plt.subplots(len(report), len(panels), figsize=(4.4 * len(panels), 3.2 * len(report)), squeeze=False)
    for row, (concept, res) in zip(axes, report.items()):
        starts = sorted({s['start'] for s in res['settings'].values()})
        for ax, (key, title) in zip(row, panels):
            for kind, color in KIND_COLORS.items():
                entries = sorted((s for s in res['settings'].values() if s['kind'] == kind), key=lambda s: s['start'])
                if key == 'max_valid_val_effect':
                    ax.plot([s['start'] for s in entries], [s[key] for s in entries], color=color,
                            linewidth=2, marker='o', markersize=6, label=KIND_LABELS[kind])
                    continue
                entries = [s for s in entries if key in s['shares']]
                if not entries:
                    continue
                x = np.array([s['start'] for s in entries])
                y = np.array([s['shares'][key]['estimate'] for s in entries])
                bounds = np.array([[s['shares'][key]['ci_low'], s['shares'][key]['ci_high']] for s in entries]).T
                ax.errorbar(x, y, yerr=np.abs(bounds - y), color=color, linewidth=2, marker='o', markersize=6,
                            capsize=3, label=KIND_LABELS[kind])
                # hollow markers: calibration did not reach the shared target
                unmatched = [i for i, s in enumerate(entries) if not s['calibration_matched']]
                ax.plot(x[unmatched], y[unmatched], 'o', color=color, markerfacecolor='white', markersize=6, zorder=3)
            if key != 'max_valid_val_effect':
                ax.axhline(0, color='#666666', linewidth=0.8)
            ax.set_xticks(starts)
            ax.set_xlim(starts[0] - 1, starts[-1] + 1)
            if not ax.lines:
                ax.text(0.5, 0.5, 'no reliable effect', transform=ax.transAxes, ha='center', color='#666666', fontsize=9)
                ax.set_yticks([])
            ax.set_xlabel('start layer L')
            ax.set_title(f'{concept}: {title}', loc='left', fontsize=10)
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', color='#efefef')
            ax.set_axisbelow(True)
        # handles from the first panel, which has both series even if the share panels are empty
        row[-1].legend(handles=row[0].get_legend_handles_labels()[0], title='steered', frameon=False,
                       bbox_to_anchor=(1.01, 1), loc='upper left')
    fig.text(0, -0.01, 'Bars are 95% bootstrap intervals. Hollow markers: effect not matched to the target. '
                       'Missing points: no reliable effect.', fontsize=8, color='#444444')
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

    model_dir = f"layer_steering/{args.model_path.split('/')[-1]}"
    rng = np.random.default_rng(args.seed)
    report = {c: analyze_concept(os.path.join(model_dir, c), args.n_boot, rng) for c in args.concepts}

    tests = [test for res in report.values() for test in res['tests'].values()]
    for test, p in zip(tests, holm([test['p_one_sided'] for test in tests])):
        test['p_holm'] = p

    print_report(report)
    with open(os.path.join(model_dir, 'analysis.json'), 'w') as f:
        json.dump(report, f, indent=4)
    plot_layers(report, os.path.join(model_dir, 'layer_shares.png'))
    print(f'\nsaved analysis to {model_dir}')
