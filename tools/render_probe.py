"""Compare the two correction budgets with controlled replays and channel diagnostics."""
import argparse
import gc
import json
import math
from pathlib import Path
import struct

import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

from bundle import digest
from distill import model, windows
from donor_stream import token_hash, project, WIDTH
from spike_update import read_features
from transfer_report import effect, read, test_data

KINDS = ('mlp.down_proj', 'self_attn.o_proj', 'self_attn.v_proj')
GAIN = (.5, .75, 1., 1.25, 1.5)


def identify(key):
    for i, k in enumerate(KINDS):
        if key.endswith('.'+k+'.weight'):
            return int(key.split('.')[2]), i
    return -1, -1


def per_channel(x):
    return torch.cat([x.sum(1), x.sum(0)])


def relative(before, after):
    return (per_channel((after.float()-before.float()).square()) /
            per_channel(before.float().square()).clamp_min(1e-18)).sqrt()


def load(root, cache, name):
    info = read(root/name/'measurement.json')
    path = cache/(name+'.safetensors')
    if digest(path) != info['checkpoint']['decoded_sha256']:
        raise ValueError('Changed recovery for '+name)
    return load_file(path, device='cuda')


def init(base):
    net = model().bfloat16()
    # Casting the whole model to BF16 also casts the rotary frequencies.
    # Use the same FP32 frequencies as the original streamed evaluation.
    net.model.rotary_emb = Qwen2RotaryEmbedding(net.config, device='cuda')
    missing, extra = net.load_state_dict(base, strict=False)
    if missing != ['lm_head.weight'] or extra:
        raise ValueError('Unexpected child layout')
    return net


@torch.no_grad()
def mix(params, first, second, weight):
    for key, param in params.items():
        t = weight(key) if callable(weight) else weight
        if isinstance(t, torch.Tensor):
            param.copy_(torch.where(t[:, None], second[key], first[key]))
        elif t == 0 or t == 1:
            param.copy_(second[key] if t else first[key])
        else:
            param.copy_(torch.lerp(first[key].float(), second[key].float(), t).bfloat16())


@torch.inference_mode()
def frame(net, tokens, labels=None):
    picks, losses, margins = [], [], []
    head = net.lm_head.weight.float()
    # Match donor_stream.forward exactly, including the batch shape, rotary
    # frequencies, explicit causal SDPA path and in-place hidden-state buffer.
    x = net.model.embed_tokens(tokens[:, :-1])
    rotary = net.model.rotary_emb(x, torch.arange(128, device=x.device)[None, :])
    for layer in net.model.layers:
        for part in x.split(32):
            part.copy_(layer(part, position_embeddings=rotary))
    for part in x.split(32):
        part.copy_(net.model.norm(part))
    targets = tokens[:, 1:] if labels is None else labels
    for data, target in zip(x.split(4), targets.split(4), strict=True):
        scores = F.linear(data.float(), head)
        top = scores.argmax(-1)
        loss = scores.logsumexp(-1)-scores.gather(-1, target[..., None]).squeeze(-1)
        values = scores.gather(-1, top[..., None]).squeeze(-1)
        scores.scatter_(-1, top[..., None], -torch.inf)
        margins.append(values-scores.amax(-1))
        picks.append(top)
        losses.append(loss)
        del scores
    return tuple(torch.cat(x).cpu().numpy() for x in (picks, losses, margins))


def summary(f, truth, ref=None):
    ids, loss, margin = f
    if not np.isfinite(loss).all() or not np.isfinite(margin).all():
        raise ValueError('Nonfinite frame')
    result = dict(positions=ids.size, correct=int((ids == truth).sum()), nll=float(loss.mean(dtype='d')),
                  gap_median=float(np.median(margin)))
    if ref is not None:
        prev = ref[0]
        hits = (ids == truth) & (prev != truth)
        misses = (ids != truth) & (prev == truth)
        result.update(fixed=int(hits.sum()), broken=int(misses.sum()), changes=int((ids != prev).sum()))
    return result


def sensitivity(net, weights, narrow, wide, tokens, labels, gained, lost):
    """Midpoint derivative of the reference-token log probability for each cohort.

    Exact BF16 replays define both cohorts. Differentiate a smooth FP32
    approximation at the middle of the narrow-to-wide displacement.
    """
    net.float()
    for key, p in weights.items():
        p.data.copy_((narrow[key].float()+wide[key].float())*.5)
        p.requires_grad_(True)
    groups = []
    for mask, sign in [(gained, 1), (lost, -1)]:
        if not mask.any():
            raise ValueError('Empty flip cohort')
        net.zero_grad(set_to_none=True)
        masks = torch.tensor(mask, device='cuda').split(4)
        for batch, target, keep in zip(tokens.split(4), labels.split(4), masks, strict=True):
            if not bool(keep.any()):
                continue
            hidden = net.model(batch[:, :-1], use_cache=False).last_hidden_state
            scores = net.lm_head(hidden[keep])
            loss = F.cross_entropy(scores.float(), target[keep], reduction='sum')
            (-sign*loss/int(mask.sum())).backward()
        credit = {}
        for key, p in weights.items():
            if p.ndim == 2:
                credit[key] = per_channel(p.grad*(wide[key].float()-narrow[key].float()))
        groups.append(credit)
    net.zero_grad(set_to_none=True)
    net.requires_grad_(False).bfloat16()
    net.model.rotary_emb = Qwen2RotaryEmbedding(net.config, device='cuda')
    return groups


def address_load(keys):
    # Absolute bank indices are separate for input and output channels.
    width = len(keys)//32
    index = ((keys >> 1) % width)+np.arange(16)*width
    counts = np.bincount(index.ravel(), minlength=16*width)
    return counts[index].mean(1)


def fields(root, folder, base, narrow, wide, good, bad, donor, target):
    row_keys = []
    layout = read_features(root/'base'/'spikes.bin')
    header = json.loads((root/'base'/'layout.bin').read_bytes()[8:])
    names = {int(v['data_offsets'][0])//2: k for k, v in header.items() if k in good}
    if set(layout) != set(names) or len(names) != 72:
        raise ValueError('Channel map does not cover all projections')
    records, groups = [], []
    for offset, (keys, _) in layout.items():
        k = names[offset]
        layer, kind = identify(k)
        n, m = base[k].shape
        row_keys.append((k, n))
        if len(keys) != n+m or kind < 0:
            raise ValueError('Unexpected channel layout')
        x = relative(base[k], narrow[k])
        y = relative(base[k], wide[k])
        channels = torch.stack([x, y, good[k], bad[k]], 1).cpu().numpy()
        for axis, (part, codes) in enumerate([(channels[:n], keys[:n]), (channels[n:], keys[n:])]):
            load = address_load(codes)
            data = np.column_stack([np.full(len(part), layer), np.full(len(part), kind),
                                    np.full(len(part), axis), part, load])
            records.append(data.astype('<f4'))
            groups.append(dict(layer=layer, projection=KINDS[kind], axis=axis, channels=len(part),
                               narrow_rms=float(np.median(part[:, 0])), wide_rms=float(np.median(part[:, 1])),
                               gain=float(part[:, 2].sum()), harm=float(part[:, 3].sum())))
    xyz = (folder.parents[1]/'channels.fp16').read_bytes()
    a = np.concatenate(records)
    if len(xyz) != len(a)*6 or not np.isfinite(a).all():
        raise ValueError('Invalid coordinates or channels')
    # An interleaved frame ties each diagnostic to its learned 3D position.
    loc = np.frombuffer(xyz, '<f2').reshape(-1, 3)
    combined = np.column_stack([loc, a]).astype('<f4')
    if not np.isfinite(combined).all():
        raise ValueError('Invalid positions')
    with (folder/'channels.bin').open('wb') as f:
        f.write(struct.pack('<4sIIII', b'SRD1', len(a), combined.shape[1], int(donor), target == 'donor'))
        combined.tofile(f)
    rows = a[a[:, 2] == 0]
    up, down = rows[:, 5].clip(min=0), rows[:, 6].clip(min=0)
    count = len(up)//10
    overlap = len(set(np.argsort(up)[-count:]) & set(np.argsort(down)[-count:]))
    # A spatial gating control. Equal-population cuts on the three learned
    # axes define a global 8^3 grid. Randomize within each matrix to test
    # whether location helps beyond the fraction of rows selected per block.
    points = loc[a[:, 2] == 0].astype('d')
    cell = np.zeros(len(points), dtype='i')
    for axis in points.T:
        cuts = np.quantile(axis, np.arange(1, 8)/8)
        cell = 8*cell + np.searchsorted(cuts, axis)
    pressure = np.bincount(cell, weights=rows[:, 5]-rows[:, 6])
    keep = pressure[cell] > 0
    rng = np.random.default_rng(192)
    spatial, shuffled = {}, {}
    pos = 0
    for k, n in row_keys:
        part = keep[pos:pos+n]
        spatial[k] = torch.tensor(part, device='cuda')
        shuffled[k] = torch.tensor(rng.permutation(part), device='cuda')
        pos += n
    maps = dict(channels=len(a), voxel_rows=int(keep.sum()), occupied=int(len(np.unique(cell))),
                rows=len(up), top_count=count, both_top=int(overlap),
                median_narrow=float(np.median(rows[:, 3])), median_wide=float(np.median(rows[:, 4])),
                channel_sha256=digest(folder/'channels.bin'), groups=groups)
    return maps, spatial, shuffled


def replays(net, params, base, narrow, wide, val, root, folder, labels, donor, target):
    truth = labels.cpu().numpy()
    val_log = {}

    def render(name, a, b, weight):
        mix(params, a, b, weight)
        buf = frame(net, val, labels)
        val_log[name] = summary(buf, truth, start if name != 'narrow' else None)
        print('Replay', name, val_log[name]['correct'], round(val_log[name]['nll'], 5), flush=True)
        return buf

    start = render('narrow', base, narrow, 1.)
    end = render('wide', base, wide, 1.)
    gained = (start[0] != truth) & (end[0] == truth)
    lost = (start[0] == truth) & (end[0] != truth)
    good, bad = sensitivity(net, params, narrow, wide, val, labels, gained, lost)
    maps, spatial, shuffled = fields(root, folder, base, narrow, wide, good, bad, donor, target)
    for k in range(24):
        render('block_'+str(k), narrow, wide, lambda key: int(identify(key)[0] == k))
    for k in range(-1, 3):
        render('vectors' if k == -1 else KINDS[k], narrow, wide, lambda key: int(identify(key)[1] == k))
    # Hold vectors at narrow for all row and block interventions.
    selected = [i for i in range(24) if val_log['block_'+str(i)]['nll'] < val_log['narrow']['nll']]
    use_layers = lambda k: int(identify(k)[0] in selected)
    masks = {k: (good[k][:p.shape[0]] > bad[k][:p.shape[0]]) if p.ndim == 2 else 0 for k, p in params.items()}
    render('rows', narrow, wide, masks.get)
    render('blocks', narrow, wide, use_layers)
    variants = {'narrow': (base, narrow, 1.), 'wide': (base, wide, 1.),
                'rows': (narrow, wide, masks.get), 'blocks': (narrow, wide, use_layers)}
    for tag, field in [('spatial', spatial), ('shuffled', shuffled)]:
        weights = (narrow, wide, lambda k, f=field: f.get(k, 0))
        render(tag, *weights)
        variants[tag] = weights
    for label, src, dest, gains in [('narrow', base, narrow, GAIN), ('wide', base, wide, GAIN),
                                    ('mix', narrow, wide, (.25, .5, .75))]:
        for gain in gains:
            if gain != 1.:
                key = label+'_'+str(gain)
                render(key, src, dest, gain)
                variants[key] = (src, dest, gain)
    strengths = [k for k in variants if k not in ('rows', 'blocks', 'spatial', 'shuffled')]
    best = min(strengths, key=lambda k: val_log[k]['nll'])
    report = dict(validation=val_log, fields=maps, blocks=selected, selected=best,
                  wide_rows=sum(int(x.sum()) for x in masks.values() if torch.is_tensor(x)))
    selected = ['narrow', 'wide', 'rows', 'blocks', 'spatial', 'shuffled', 'mix_0.5', best]
    return {k: variants[k] for k in selected}, report


@torch.no_grad()
def validation_picks(folder, val):
    path = folder/'targets.safetensors'
    meta = read(folder/'reference.json')
    if meta['val_sha256'] != token_hash(val) or meta['targets_sha256'] != digest(path):
        raise ValueError('Unexpected donor validation states')
    tensors = load_file(path)
    head = tensors['head'].cuda()
    selected = torch.cat([project(t.cuda().float(), head).argmax(-1) for t in tensors['val'].split(4)])
    if selected.shape != val[:, 1:].shape or int(selected.max()) >= WIDTH:
        raise ValueError('Incompatible validation labels')
    return selected


def run(a, donor):
    torch.set_float32_matmul_precision('highest')
    folder = a.dir/a.target/donor
    folder.mkdir(parents=True, exist_ok=True)
    val = windows('validation', 64, seed=287)
    labels = validation_picks(a.states/donor, val) if a.target == 'donor' else val[:, 1:]
    test, _, hashes = test_data(a.source)
    truth = test[:, 1:].cpu().numpy()
    root = a.children
    if read(a.dir/'capture.json') != dict(base=digest(a.cache/'base.safetensors'),
                                           spikes=digest(root/'base'/'spikes.bin'),
                                           positions=digest(a.dir/'channels.fp16')):
        raise ValueError('Capture inputs changed')
    names = ['base', 'spike_'+donor, 'wide_'+donor]
    base, narrow, wide = [load(root, a.cache, k) for k in names]
    net = init(base)
    params = {k: v for k, v in net.named_parameters() if v.ndim == 1 or identify(k)[1] >= 0}
    for k in base.keys()-params.keys():
        if not torch.equal(base[k], narrow[k]) or not torch.equal(base[k], wide[k]):
            raise ValueError('Unexpected change in '+k)
    variants, report = replays(net, params, base, narrow, wide, val, root, folder, labels, donor, a.target)
    meta = read(a.states/donor/'reference.json')
    if digest(a.states/donor/'test.npy') != meta['picks_sha256'] or meta['input_sha256'] != hashes:
        raise ValueError('Different donor measurements')
    ref = np.load(a.states/donor/'test.npy')
    report.update(donor=donor, target=a.target, donor_picks_sha256=meta['picks_sha256'],
                  validation_sha256=token_hash(val), test_sha256=hashes, test={}, checkpoints={})
    frames = {}
    for label, weights in variants.items():
        mix(params, *weights)
        buf = frames[label] = tuple(x[len(val):] for x in frame(net, torch.cat([val, test])))
        ids, losses, margins = buf
        if label in ('narrow', 'wide'):
            src = root/names[1 if label == 'narrow' else 2]
            expected = read(src/'measurement.json')
            if (digest(src/'test.npy') != expected['picks_sha256'] or expected['input_sha256'] != hashes
                    or expected['val_sha256'] != token_hash(val)
                    or not np.array_equal(ids, np.load(src/'test.npy'))):
                count = int((ids != np.load(src/'test.npy')).sum())
                raise ValueError(f'Endpoint did not reproduce {label}, {count} different decisions')
            report['checkpoints'][label] = expected['checkpoint']['decoded_sha256']
        start = frames['narrow']
        result = summary(buf, truth, start)
        result.update(matches=int((ids == ref).sum()),
                      donor_fixed=int(((ids == ref) & (start[0] != ref)).sum()),
                      donor_broken=int(((ids != ref) & (start[0] == ref)).sum()),
                      accuracy=effect(ids, start[0], truth),
                      agreement=effect(ids, start[0], ref))
        print('Test', donor, label, result['correct'], result['matches'], result['fixed'], result['broken'], flush=True)
        report['test'][label] = result
    x, y = frames['narrow'], frames['wide']
    changed = x[0] != y[0]
    bins = []
    for lo, hi in [(0., .25), (.25, .5), (.5, 1.), (1., 2.), (2., math.inf)]:
        mask = (x[2] >= lo) & (x[2] < hi)
        bins.append(dict(min_gap=lo, positions=int(mask.sum()), changed=int((mask & changed).sum()),
                         donor_fixed=int((mask & changed & (y[0] == ref)).sum()),
                         donor_broken=int((mask & changed & (x[0] == ref)).sum()),
                         fixed=int((mask & changed & (y[0] == truth)).sum()),
                         broken=int((mask & changed & (x[0] == truth)).sum())))
    report['margin_bins'] = bins
    np.savez(folder/'frames.npz', truth=truth, **{k: v[0] for k,v in frames.items()})
    (folder/'scores.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('out/debug/cache'))
    p.add_argument('--dir', type=Path, default=Path('out/debug'))
    p.add_argument('--children', type=Path, default=Path('out/donors'))
    p.add_argument('--states', type=Path, default=Path('out/donors'))
    p.add_argument('--source', type=Path, default=Path('out/rate'))
    p.add_argument('--target', choices=['donor', 'text'], default='donor')
    p.add_argument('--donors', nargs='+', choices=['14', '32'], default=['32', '14'])
    args = p.parse_args()
    for size in args.donors:
        run(args, size)
        gc.collect()
        torch.cuda.empty_cache()
