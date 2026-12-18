"""Compare sub-300 MB reconstructions to the unmodified Qwen2.5-1.5B-Instruct."""
import argparse
import gc
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import safe_open

from distill import ORIGINAL, restore, windows
from family_report import evaluate
from generator_report import feature_use
from parent_pack import METHODS, location
from parent_vq import MODEL, LIMIT, EMBED, members
from transfer import teacher
from transfer_report import effect, read


@torch.inference_mode()
def diagnose(root):
    """Swap the tied embedding for attribution only. Hybrids are outside the budget."""
    torch.set_float32_matmul_precision('highest')
    net = teacher()
    x = windows('validation', 16, seed=393)
    result = {}
    ref, layers = [], []
    for method in ('parent', 'only_embedding', 'pure', 'only_blocks', 'spike'):
        if method in ('pure', 'spike'):
            restore(net, location(root, method))
        if method in ('only_embedding', 'only_blocks'):
            checkpoint = location(root, 'pure') if method == 'only_embedding' else MODEL
            with safe_open(checkpoint, framework='pt') as f:
                net.model.embed_tokens.weight.copy_(f.get_tensor(EMBED))
        if net.model.embed_tokens.weight.data_ptr() != net.lm_head.weight.data_ptr():
            raise ValueError('Untied embedding')
        matches = 0
        similarity = []
        for i, b in enumerate(x.split(2)):
            out = net(b[:, :-1], use_cache=False, output_hidden_states=True)
            pick = out.logits.argmax(-1)
            if method == 'parent':
                ref.append(pick)
                layers.append(out.hidden_states)
            matches += int((pick == ref[i]).sum())
            similarity.append([float(F.cosine_similarity(a, z, dim=-1).mean())
                               for a, z in zip(out.hidden_states, layers[i], strict=True)])
            del out
        result[method] = dict(matches=matches, positions=x.shape[0]*128,
                              mean_hidden_cosine=np.mean(similarity, axis=0).tolist())
        print('Diagnostic', method, matches, flush=True)
    (root/'diagnostic.json').write_text(json.dumps(result, indent=2)+'\n')


def run(root, source, family, reuse):
    cache = root/'measurements'
    cache.mkdir(exist_ok=True)
    paths = dict(large=MODEL, original=ORIGINAL)
    if reuse:
        for name in paths:
            for suffix in ('.json', '.npy'):
                path = family/'measurements'/(name+suffix)
                if path.is_file() and not (cache/path.name).exists():
                    shutil.copyfile(path, cache/path.name)
    for method in METHODS:
        paths[method] = location(root, method)
    report, picks, truth = evaluate(paths, root, source, reuse, parent_trials=METHODS)
    training = {m: read(root/m/'training.json') for m in ('vectors', 'direct', 'spike')}
    report['training'] = training
    report['calibration'] = read(root/'calibration/calibration.json')
    report['diagnostic'] = read(root/'diagnostic.json')
    report['readout'] = feature_use(root)
    report['quantization'] = {}
    for m in ('base', 'pure'):
        folder = paths[m].parent
        report['quantization'][m] = read(folder/'quantization.json')
        with (folder/'embedding.bin').open('rb') as f:
            f.seek(8)
            a, b = np.unique(np.frombuffer(f.read(151936), dtype='u1'), return_counts=True)
            report['quantization'][m]['embedding_rows_by_bits'] = {str(k): int(v) for k, v in zip(a, b)}
    prior = read(family/'scores.json')['models']
    for name in ('large', 'original'):
        data = report['models'][name]
        for key in ('checkpoint', 'correct', 'large', 'small', 'completed', 'parent_exact'):
            if data[key] != prior[name][key]:
                raise ValueError('Control changed')
    for m in METHODS:
        model = report['models'][m]
        check = model['checkpoint']
        if check['zip_bytes'] >= LIMIT or set(check['files']) != set(members(m)):
            raise ValueError('Inconsistent archive')
        model['shortfall_98'] = int(np.ceil(.98*truth.size))-model['large']['matches']
        if m in training:
            base = 'pure' if m == 'vectors' else 'base'
            if training[m]['base_sha256'] != report['models'][base]['checkpoint']['decoded_sha256']:
                raise ValueError('Incorrect training base')
    for field in ('steps', 'training_positions', 'validation_positions', 'seed'):
        if len({v[field] for v in training.values()}) != 1:
            raise ValueError('Mismatched controls')
    report['contrasts'] = {}
    for name, control in [('spike', 'pure'), ('spike', 'base'), ('spike', 'direct'),
                          ('spike', 'vectors'), ('vectors', 'pure'), ('direct', 'base')]:
        report['contrasts'][name+'_vs_'+control] = {
            key: effect(picks[name], picks[control], target)
            for key, target in [('agreement', picks['large']), ('accuracy', truth)]}
    (root/'scores.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/parent'))
    p.add_argument('--source', type=Path, default=Path('out/rate'))
    p.add_argument('--family', type=Path, default=Path('out/family'))
    p.add_argument('--reuse', action='store_true')
    p.add_argument('--stage', choices=['all', 'diagnose', 'score'], default='all')
    a = p.parse_args()
    if a.stage in ('all', 'diagnose'):
        diagnose(a.dir)
        gc.collect()
        torch.cuda.empty_cache()
    if a.stage in ('all', 'score'):
        run(a.dir, a.source, a.family, a.reuse)
