"""Compare precision changes and block scale fitting to the same parent controls."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from bundle import digest
from distill import ORIGINAL
from family_report import evaluate
from layer_budget import records
from parent_audit import audit
from parent_pack import METHODS, location
from parent_vq import MODEL, entries
from transfer_report import effect, read


def check_streams(parent, root):
    shift, fit = root/'shift', root/'fit'
    for name in ('layout.bin', 'network.bin', 'embedding.bin', 'vectors.bf16'):
        if len({digest(p/name) for p in (parent, shift, fit)}) != 1:
            raise ValueError('Unexpected change to '+name)
    layout = (parent/'layout.bin').read_bytes()
    shapes = {k: shape for _, k, shape in entries(layout)}
    streams = [records(p/'projections.bin', layout) for p in (parent, shift, fit)]
    if len({next(stream)[1] for stream in streams}) != 1:
        raise ValueError('Codebooks changed')
    plan = read(shift/'plan.json')
    changed, total, moved, updates = 0, 0, 0, {}
    for (k, a), (kb, b), (kc, c) in zip(*streams, strict=True):
        n = sum(shapes[k])
        if k != kb or k != kc or a[0] != b[0] or b[:2] != c[:2] or b[2][2*n:] != c[2][2*n:]:
            raise ValueError('Indices changed during fitting')
        if a != b:
            updates[k] = b[1]
            moved += max(0, len(b[2])-len(a[2]))
        x, y = (np.frombuffer(rec[2], dtype='<f2', count=n) for rec in (b, c))
        if not np.array_equal(np.signbit(x), np.signbit(y)):
            raise ValueError('Sign flip in fitted scales')
        total += n
        changed += int((x != y).sum())
    if updates != plan['changes']:
        raise ValueError('Allocation mismatch')
    return dict(moved_bytes=moved, scales=total, changed_scales=changed, changes=updates,
                layers=read(fit/'plan.json')['layers'])


def run(root, source, parent, reuse):
    cache = root/'measurements'
    cache.mkdir(exist_ok=True)
    paths = dict(large=MODEL, original=ORIGINAL)
    candidates = {m: (location(parent, m), m) for m in METHODS}
    if reuse:
        for name in (*paths, *candidates):
            for ext in ('.json', '.npy'):
                path = parent/'measurements'/(name+ext)
                if path.is_file() and not (cache/path.name).exists():
                    shutil.copyfile(path, cache/path.name)
    for branch, methods in [('shift', ('base', 'spike')), ('fit', ('base', 'spike', 'direct'))]:
        for m in methods:
            candidates[branch+'_'+m] = (location(root/branch, m), m)
    paths.update({key: v[0] for key, v in candidates.items()})
    report, picks, truth = evaluate(paths, root, source, reuse, parent_trials=candidates)
    report['allocation'] = check_streams(parent, root)
    prior = read(parent/'scores.json')['models']
    models = report['models']
    for name in ('large', 'original', *METHODS):
        for key in ('large', 'correct', 'completed', 'checkpoint'):
            if models[name][key] != prior[name][key]:
                raise ValueError('Prior control differs for '+name)
    training = report['training'] = {}
    for name, (path, method) in candidates.items():
        models[name]['shortfall_98'] = int(np.ceil(.98*truth.size))-models[name]['large']['matches']
        if models[name]['checkpoint']['zip_bytes'] != prior[method]['checkpoint']['zip_bytes']:
            raise ValueError('Budget changed')
        if method in ('direct', 'spike'):
            log = read(path.parent/'training.json')
            base = name.removesuffix(method)+'base'
            if log['base_sha256'] != models[base]['checkpoint']['decoded_sha256']:
                raise ValueError('Different base')
            training[name] = log
    for key in ('seed', 'steps', 'training_positions', 'validation_positions'):
        if len({v[key] for v in training.values()}) != 1:
            raise ValueError('Training controls differ')
    contrasts = report['contrasts'] = {}
    for name, control in [('shift_base', 'base'), ('shift_spike', 'spike'), ('fit_base', 'shift_base'),
                          ('fit_spike', 'shift_spike'), ('fit_spike', 'spike'), ('fit_direct', 'direct'),
                          ('fit_spike', 'fit_direct'), ('fit_spike', 'pure'), ('fit_spike', 'vectors')]:
        contrasts[name+'_vs_'+control] = {
            key: effect(picks[name], picks[control], target)
            for key, target in [('agreement', picks['large']), ('accuracy', truth)]}
    (root/'scores.json').write_text(json.dumps(report, indent=2)+'\n', newline='\n')
    audit(root, source, candidates)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/layers'))
    p.add_argument('--parent', type=Path, default=Path('out/parent'))
    p.add_argument('--source', type=Path, default=Path('out/rate'))
    p.add_argument('--reuse', action='store_true')
    args = p.parse_args()
    run(args.dir, args.source, args.parent, args.reuse)
