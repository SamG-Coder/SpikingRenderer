"""Measure complete generated checkpoints against original Qwen and byte-matched controls."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from distill import ORIGINAL
from family_report import evaluate
from generator import LIMIT, STEPS, read
from spike_update import read_features
from transfer import DONOR
from transfer_report import effect


def feature_use(folder):
    layout = json.loads((folder/'layout.bin').read_bytes()[8:])
    shapes = {d['data_offsets'][0]//2: d['shape'] for k, d in layout.items() if k != '__metadata__'}
    uses = []
    for offset, (codes, _) in read_features(folder/'spikes.bin').items():
        rows, cols = shapes[offset]
        if len(codes) != rows+cols:
            raise ValueError('Bad feature dimensions')
        for axis in (codes[:rows], codes[rows:]):
            width = len(axis)//32
            ids = (axis >> 1) % width + np.arange(16)*width
            uses.extend(np.bincount(ids.flatten(), minlength=width*16).tolist())
    return dict(vectors=len(uses), minimum=min(uses), maximum=max(uses), mean=float(np.mean(uses)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=Path('out/generator'))
    parser.add_argument('--source', type=Path, default=Path('out/rate'))
    parser.add_argument('--family', type=Path, default=Path('out/family'))
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--scales', nargs='+', choices=STEPS, default=list(STEPS))
    parser.add_argument('--extra', nargs='*', default=[])
    args = parser.parse_args()
    root = args.dir
    controls = dict(large=DONOR/'model.safetensors', original=ORIGINAL, baseline=args.source/'rate.safetensors',
                    adapter=args.family/'adapter/rate-kl-adapter.safetensors')
    cache = root/'measurements'
    if args.reuse:
        cache.mkdir(exist_ok=True)
        for name in controls:
            for suffix in ('.json', '.npy'):
                old = args.family/'measurements'/(name+suffix)
                if old.exists() and not (cache/old.name).exists():
                    shutil.copyfile(old, cache/old.name)
    paths = controls.copy()
    trials = []
    comparisons = []
    for scale in args.scales:
        if scale != 'tiny':
            paths['base_'+scale] = root/'base'/scale/'rate.safetensors'
        trials.extend([kind+'_'+scale for kind in ('spike', 'direct')])
        comparisons.append(('spike_'+scale, 'direct_'+scale))
    trials.extend(args.extra)
    training = {}
    for name in trials:
        if name in paths or not name.isidentifier():
            parser.error('Use unique trial directory names')
        paths[name] = root/name/'rate-kl-adapter.safetensors'
        config = read(root/name/'rate-train.json')
        scale = config['base']
        ref = 'baseline' if scale == 'tiny' else 'base_'+scale
        if ref not in paths:
            parser.error('Include the corresponding base scale')
        if name in args.extra:
            kind = 'spike' if config['generated'] else 'direct'
            comparisons.append((name, kind+'_'+scale))
            paired = name.replace('spike_', 'direct_', 1)
            if config['generated'] and paired in args.extra:
                comparisons.append((name, paired))
        comparisons.extend((name, prior) for prior in dict.fromkeys([ref, 'adapter', 'baseline']))
        training[name] = config
    report, choices, truth = evaluate(paths, root, args.source, args.reuse)
    report['training'] = training
    report['readout_uses'] = {s: feature_use(root/'base'/s) for s in args.scales}
    report['contrasts'] = {}
    for name, cfg in training.items():
        model = report['models'][name]['checkpoint']
        base = 'baseline' if cfg['base'] == 'tiny' else 'base_'+cfg['base']
        if report['models'][base]['checkpoint']['decoded_sha256'] != cfg['base_sha256']:
            raise ValueError('Base checkpoint differs')
        if model['zip_bytes'] >= LIMIT or model['zip_bytes'] != cfg['base_bytes']+cfg['adapter_bytes']+98:
            raise ValueError('Incorrect size accounting for '+name)
    for scale in args.scales:
        pooled = training['spike_'+scale]
        direct = training['direct_'+scale]
        if (pooled['base_sha256'] != direct['base_sha256'] or pooled['adapter_bytes']-direct['adapter_bytes'] != 72*4
                or pooled['training_positions'] != direct['training_positions']):
            raise ValueError('Unmatched pair for '+scale)
    for name, control in comparisons:
        report['contrasts'][name+'_vs_'+control] = {
            key: effect(choices[name], choices[control], reference)
            for key, reference in [('agreement', choices['large']), ('accuracy', truth)]}
    for name in trials:
        variant = training[name]
        if name not in args.extra or not variant['generated']:
            continue
        paired = name.replace('spike_', 'direct_', 1)
        if paired in training:
            other = training[paired]
            for field in ('base_sha256', 'top_weight', 'training_positions', 'steps'):
                if variant[field] != other[field]:
                    raise ValueError('Different extended training configurations')
            if variant['adapter_bytes']-other['adapter_bytes'] != 288:
                raise ValueError('Different extended budgets')
    # An optional repeat stores the final direct checkpoint. Compare it to
    # the generated run only if that run also selected its final update.
    for name in args.extra:
        if not name.endswith('_last') or training[name]['generated']:
            continue
        trial = name.removesuffix('_last')
        generated = trial.replace('direct_', 'spike_', 1)
        if generated not in training or trial not in training:
            continue
        other, fixed = training[generated], training[name]
        if other['selected'] != other['steps']:
            continue
        for field in ('base_sha256', 'top_weight', 'training_positions', 'steps', 'adapter_bytes',
                      'ranks', 'lr', 'adapter_lr', 'reg'):
            if training[trial][field] != fixed[field]:
                raise ValueError('Unmatched fixed-step repeat')
        if fixed['selected'] != fixed['steps'] or fixed['selection_rule'] != 'last_step':
            raise ValueError('Missing final checkpoint')
        for ref in (generated, trial):
            report['contrasts'][ref+'_vs_'+name] = {
                key: effect(choices[ref], choices[name], target)
                for key, target in [('agreement', choices['large']), ('accuracy', truth)]}
    prior = read(args.family/'scores.json')
    for k in controls:
        if (prior['models'][k]['large'] != report['models'][k]['large'] or
                prior['models'][k]['correct'] != report['models'][k]['correct']):
            raise ValueError('Control differs from family report')
    parent = choices['large']
    for name, chosen in choices.items():
        different = chosen != parent
        breakdown = dict(parent_only_correct=int((different & (parent == truth)).sum()),
                         student_only_correct=int((different & (chosen == truth)).sum()),
                         neither_correct=int((different & (chosen != truth) & (parent != truth)).sum()))
        result = report['models'][name]
        if sum(breakdown.values()) + result['large']['matches'] != truth.size:
            raise RuntimeError('Disagreement counts do not balance')
        result['disagreements'] = breakdown
    threshold = int(np.ceil(.98*truth.size))
    for name in trials:
        result = report['models'][name]
        result['shortfall_98'] = max(0, threshold-result['large']['matches'])
    (root/'scores.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
