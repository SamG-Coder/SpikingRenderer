"""Compare both donors and the child controls on exactly the same test decisions."""
import argparse
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from bundle import digest
from distill import windows
from donor_score import BLENDS, CHILDREN, archive
from donor_train import RANKS, check_size
from donor_stream import CONTROLS, MANIFEST, STEPS, token_hash
from transfer_report import compare, effect, read, test_data

REFERENCES = [*CONTROLS, *MANIFEST]


def alignment(child, donor):
    """All block pairs, plus a summary using a fixed relative-depth match."""
    if child.shape[1:] != donor.shape[1:] or child.ndim != 3:
        raise ValueError('Layer probes differ')
    sim = child.reshape(len(child), -1) @ donor.reshape(len(donor), -1).T
    if not np.isfinite(sim).all() or abs(sim).max() > 1.0001:
        raise ValueError('Invalid CKA')
    levels = np.rint(np.linspace(0, len(donor)-1, len(child))).astype(int)
    values = sim[np.arange(len(child)), levels]
    return dict(mean=float(values.mean()), donor_blocks=levels.tolist(), cka=values.tolist()), sim


def normalize_probes(grams):
    # The first state has no prefix and can dominate unscaled Gram products.
    # Recenter the remaining states, normalize each to unit norm, then recenter
    # the cosine matrix. All operations use the stored inner products.
    def center(g):
        return g-g.mean(1, keepdims=True)-g.mean(2, keepdims=True)+g.mean((1, 2), keepdims=True)

    keep = np.arange(grams.shape[-1]) % 128 != 0
    g = center(grams.astype(np.float64)[:, keep, :][:, :, keep])
    norm = np.sqrt(np.maximum(np.diagonal(g, axis1=1, axis2=2), 1.e-24))
    g = center(g/norm[:, None, :]/norm[:, :, None])
    return g/np.linalg.norm(g, axis=(1, 2), keepdims=True).clip(1.e-12)


def split_choices(chosen, first, second, truth):
    diff = first != second
    matches = int((diff & (chosen == first)).sum())
    other = int((diff & (chosen == second)).sum())
    n = int(diff.sum())
    return dict(positions=n, choose_14=matches, choose_32=other, neither=n-matches-other,
                correct=int((diff & (chosen == truth)).sum()))


def transfers(ids, base, donor, truth):
    """Count correct and incorrect donor choices adopted relative to a fixed base."""
    opportunity = (base != truth) & (donor == truth)
    risk = (base == truth) & (donor != truth)
    return dict(opportunities=int(opportunity.sum()), fixed=int((opportunity & (ids == donor)).sum()),
                risks=int(risk.sum()), copied_errors=int((risk & (ids == donor)).sum()),
                all_gains=int(((base != truth) & (ids == truth)).sum()),
                all_losses=int(((base == truth) & (ids != truth)).sum()))


def preference(first, second, a, b):
    """Difference in own-donor matches between assignments, counting each child once."""
    mask = a != b
    count = mask.sum(1)
    if not count.sum():
        raise ValueError('No disagreements')
    same = (first == a).sum(1)+(second == b).sum(1)
    swapped = (first == b).sum(1)+(second == a).sum(1)
    delta = same-swapped
    # Terms cancel where the two references agree. Resample full windows,
    # dividing by the actual number of disagreements in each paired draw.
    rng = np.random.default_rng(8958)
    draws = []
    for _ in range(40):
        i = rng.integers(len(delta), size=(250, len(delta)))
        denom = count[i].sum(1)
        valid = denom > 0
        draws.extend(50*delta[i].sum(1)[valid]/denom[valid])
    return dict(extra_matches=int(delta.sum()), positions=int(2*count.sum()),
                percentage_points=float(50*delta.sum()/count.sum()),
                paired_95_percentile_interval_pp=np.percentile(draws, [2.5, 97.5]).tolist())


def load_checked(folder, info, hashes, truth, val_hash):
    path, probes = folder/'test.npy', folder/'grams.npy'
    if (info['input_sha256'] != hashes or info['picks_sha256'] != digest(path)
            or info['grams_sha256'] != digest(probes) or info['val_sha256'] != val_hash):
        raise ValueError('Different windows or cached results for '+folder.name)
    ids = np.load(path)
    grams = np.load(probes)
    if (ids.shape != truth.shape or grams.shape != (info.get('depth', 24), 256, 256)
            or not np.issubdtype(ids.dtype, np.integer) or ids.min() < 0
            or ids.max() >= info.get('vocab', 151936) or not np.isfinite(info['nll'])):
        raise ValueError('Incorrect results for '+folder.name)
    return ids, grams


def run(root, states, source, blend=False):
    children = CHILDREN+BLENDS if blend else CHILDREN
    methods = [m for m in RANKS if m != 'blend' or blend]
    test, groups, hashes = test_data(source)
    truth = test[:, 1:].cpu().numpy()
    train_hash = token_hash(windows('train', 2*STEPS))
    val_hash = token_hash(windows('validation', 64, seed=287))
    picks, grams, logs, models = {}, {}, {}, {}
    for name in REFERENCES:
        folder = states/name
        log = logs[name] = read(folder/'reference.json')
        expected = MANIFEST[name]['revision'] if name in MANIFEST else CONTROLS[name][1]
        if (log['source'] != expected or log['size'] != name or log['train_sha256'] != train_hash
                or log['targets_sha256'] != digest(folder/'targets.safetensors')):
            raise ValueError('Reference mismatch')
        picks[name], grams[name] = load_checked(folder, log, hashes, truth, val_hash)
    training = {}
    for name in children:
        folder = root/name
        log = logs[name] = read(folder/'measurement.json')
        path, info = archive(folder)
        if (info != log['checkpoint'] or log['replies_sha256'] != digest(folder/'replies.json')
                or len(read(folder/'replies.json')) != log['chat_prompts']
                or log['completed'] != sum(y[-1] == 151645 for y in read(folder/'replies.json'))):
            raise ValueError('Native check changed')
        picks[name], grams[name] = load_checked(folder, log, hashes, truth, val_hash)
        if name == 'base':
            continue
        method, size = name.split('_')
        record = training[name] = read(folder/'training.json')
        expected = None if size == 'text' else logs[size]['targets_sha256']
        share = record.setdefault('text_share', float(size == 'text'))
        if share != (.5 if method == 'blend' else float(size == 'text')):
            raise ValueError('Unexpected supervision')
        if (record['targets_sha256'] != expected or record['train_sha256'] != train_hash
                or record['base_sha256'] != logs['base']['checkpoint']['decoded_sha256']
                or (record['method'], record['size']) != (method, size)
                or record['selected'] != STEPS or record['training_positions'] != STEPS*256):
            raise ValueError('Mismatched training conditions')
        check_size(method, logs['base']['checkpoint']['zip_bytes'], record['adapter_bytes'], info['zip_bytes'])
        if record['ranks']['.mlp.down_proj'] != RANKS[method]:
            raise ValueError('Unexpected training rank')
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                ref = folder if member in ('rate-kl.bf16', 'adapter.bin') else root/'base'
                if z.read(member) != (ref/member).read_bytes():
                    raise ValueError('Unrelated archive change')
    for key in ('seed', 'reg', 'lr', 'adapter_lr', 'steps', 'top_weight'):
        if len({log[key] for log in training.values()}) != 1:
            raise ValueError('Inconsistent training setting '+key)
    for method in methods:
        if len({logs[n]['checkpoint']['zip_bytes'] for n in training if n.startswith(method)}) != 1:
            raise ValueError('Unequal archive lengths')
    probes = {}
    normalized = {k: normalize_probes(g) for k, g in grams.items()}
    for name, ids in picks.items():
        output = models[name] = dict(
            positions=truth.size, correct=int((ids == truth).sum()), accuracy=float(100*(ids == truth).mean()),
            perplexity=math.exp(logs[name]['nll']), agreement={}, layers={}, transfers={},
            disagreement=split_choices(ids, picks['14'], picks['32'], truth))
        for ref in REFERENCES:
            score = compare(ids, picks[ref], groups)
            score['shortfall_98'] = max(0, math.ceil(.98*truth.size)-score['matches'])
            output['agreement'][ref] = score
            if name in children and ref in MANIFEST:
                output['transfers'][ref] = transfers(ids, picks['base'], picks[ref], truth)
                output['layers'][ref], _ = alignment(grams[name], grams[ref])
                normalized_pair, sim = alignment(normalized[name], normalized[ref])
                output['layers'][ref]['normalized'] = normalized_pair
                probes[name+'_'+ref] = sim
        print(name, output['accuracy'], output['perplexity'],
              [output['agreement'][r]['percent'] for r in REFERENCES], flush=True)
    contrasts = {}
    extra = [('blend_32', 'blend_14')] if blend else []
    if blend:
        for size in MANIFEST:
            extra.extend([('blend_'+size, 'spike_'+size), ('blend_'+size, 'spike_text'),
                          ('blend_'+size, 'base')])
    for name, control in extra+[('spike_32', 'spike_14'), ('direct_32', 'direct_14'),
                          ('spike_14', 'direct_14'), ('spike_32', 'direct_32'),
                          ('wide_14', 'spike_14'), ('wide_32', 'spike_32'), ('wide_32', 'wide_14'),
                          *[(k, c) for k in ('spike_14', 'spike_32', 'wide_14', 'wide_32')
                            for c in ('0.5', 'base', 'spike_0.5', 'spike_1.5', 'spike_text')]]:
        contrasts[name+'_vs_'+control] = {
            k: effect(picks[name], picks[control], target)
            for k, target in [('accuracy', truth), ('14', picks['14']), ('32', picks['32'])]}
    own = {kind: preference(picks[kind+'_14'], picks[kind+'_32'], picks['14'], picks['32'])
           for kind in methods}
    report = dict(models=models, logs=logs, training=training, contrasts=contrasts, preference=own)
    (root/'scores.json').write_text(json.dumps(report, indent=2)+'\n', newline='\n')
    layers = {k: v.astype(float).round(6).tolist() for k, v in probes.items()}
    (root/'layers.json').write_text(json.dumps(layers)+'\n', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/donors'))
    p.add_argument('--states', type=Path, default=Path('out/donors'))
    p.add_argument('--source', type=Path, default=Path('out/rate'))
    p.add_argument('--include-blend', action='store_true')
    a = p.parse_args()
    run(a.dir, a.states, a.source, a.include_blend)
