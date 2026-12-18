"""Replay packaged contextual corrections and compare matched predictions and controls."""
import argparse
import json
from pathlib import Path
import struct
from time import perf_counter
import zipfile

import numpy as np
from safetensors.torch import load_file, load as load_bytes
import torch
import torch.nn.functional as F

from bundle import digest
from donor_score import archive
from dynamic import ARMS, features, motion, reference, scores
from dynamic_capture import capture
from dynamic_infer import MEMBER, pack, predict, restore
from dynamic_train import chunks
from history_report import changes, population, read_scores
from transfer_report import read, test_data, effect


def timing(net, state, arm, data):
    sample = data[:4, :-1]
    funcs = {'child': lambda: capture(net, sample, baseline=True),
             'dynamic': lambda: predict(net, state, arm, sample)}
    measured = {k:[] for k in funcs}
    for i in range(14):
        for name in (list(funcs) if i%2 else reversed(funcs)):
            torch.cuda.synchronize()
            start = perf_counter()
            funcs[name]()
            torch.cuda.synchronize()
            if i >= 3:
                measured[name].append((perf_counter()-start)*1000)
    return dict(batch=4, length=128, device=torch.cuda.get_device_name(), milliseconds=measured,
                median={k:float(np.median(v)) for k,v in measured.items()})


def standardized(data, state):
    return ((data['x'].float()-state['mean'])/state['std']).clamp(-4, 4)


def render(path, size, points, sample, state, events):
    """Trace the effective sampling locations and discrete events, without text or token IDs."""
    z = standardized(sample, state)
    links = state['links']
    spike, keep, shift = motion(z, links, 3)
    for gpu, check in zip((spike, keep, shift), reference(z, links, 3), strict=True):
        torch.testing.assert_close(gpu, check, rtol=0, atol=1.e-6)
    x = z[0].cpu().numpy()
    links = links.cpu().numpy()
    weights = (links >= 0)/(1+(x[:, links]-x[:, :, None])**2)
    weights /= weights.sum(-1, keepdims=True).clip(1.e-6)
    offset = ((points[links]-points[:, None])*weights[..., None]).sum(-2)
    xyz = points+.5*offset
    xyz -= points.mean(0)
    xyz /= np.linalg.norm(xyz, axis=-1).max()
    s = spike[0].cpu().numpy()
    rejected = 1-keep[0].cpu().numpy()
    rejected[0] = 0
    counts = np.column_stack([(s != 0).sum(1), rejected.sum(1), events]).astype('<u4')
    frames = np.concatenate([xyz, ((s+1)/2)[..., None], rejected[..., None]], -1).astype('<f2')
    if frames.shape != (128, 896, 5) or not np.isfinite(frames).all():
        raise ValueError('Invalid context trace')
    with path.open('wb') as f:
        f.write(struct.pack('<4sIII', b'SRC1', 896, int(size), 128))
        counts.tofile(f)
        frames.tofile(f)


def coverage(data, head, ref):
    # Post hoc full-vocabulary rank, never supplied to the correction path.
    ranks = []
    for part, label in zip(data['x'].split(4), torch.tensor(ref, device=head.device).split(4), strict=True):
        logits = F.linear(part.float(), head.float())
        target = logits.gather(-1, label[..., None])
        ranks.append((logits > target).sum(-1)+1)
        del logits
    ranks = torch.cat(ranks).cpu().numpy()
    return dict(count_at_k={str(k):int((ranks <= k).sum()) for k in (1, 4, 16, 32, 64, 128, 256, 512, 1024)},
                rank_at_98=int(np.sort(ranks.ravel())[int(np.ceil(.98*ranks.size))-1]))


def report(predictions, ref, truth, masks):
    prior, ctx = predictions['child'], predictions['reject']
    results = {}
    for arm, pred in predictions.items():
        results[arm] = dict(**changes(ref, prior, pred, masks), correct=int((pred == truth).sum()),
                            vs_child=effect(pred, prior, ref), reject_minus_arm=effect(ctx, pred, ref),
                            text_vs_child=effect(pred, prior, truth))
    return results


@torch.no_grad()
def evaluate(a, size, tokens, hashes):
    folder, src = a.dir/size, a.states/size
    output = a.output/size
    output.mkdir(parents=True, exist_ok=True)
    fit = read(folder/'fit.json')
    info = read(src/'reference.json')
    if (info['input_sha256'] != hashes or info['picks_sha256'] != digest(src/'test.npy')
            or info['source'] != fit['inputs']['revision'] or info['targets_sha256'] != fit['inputs']['donor']
            or fit['points_sha256'] != digest(folder/'points.npy')):
        raise ValueError('Invalid reference')
    child = a.children/('spike_'+size)
    path, check = archive(child)
    prior, _ = read_scores(child, hashes)
    base, _ = read_scores(a.children/'base', hashes)
    wide, _ = read_scores(a.children/('wide_'+size), hashes)
    models = {}
    bundles = {}
    for arm in ARMS:
        extra = folder/(arm+'.safetensors')
        if fit['arms'][arm]['sha256'] != digest(extra):
            raise ValueError('Readout changed')
        models[arm] = load_file(extra, device='cuda')
    for arm in ('cheap', 'reject'):
        bundle = folder/(arm+'.zip')
        pack(path, bundle, folder/(arm+'.safetensors'))
        with zipfile.ZipFile(bundle) as z:
            saved = load_bytes(z.read(MEMBER))
            if z.testzip() or any(not torch.equal(t, saved[k].cuda()) for k,t in models[arm].items()):
                raise ValueError('Readout packing error')
        bundles[arm] = dict(bytes=bundle.stat().st_size, sha256=digest(bundle))
    net, state, arm = restore(folder/'reject.zip', a.exe)
    if arm != 'reject' or check['decoded_sha256'] != fit['inputs']['child']:
        raise ValueError('Unexpected model')
    models[arm] = state
    head = net.lm_head.weight
    bench = timing(net, state, arm, tokens)
    print(size, 'median ms', bench['median'], flush=True)
    data = capture(net, tokens[:, :-1])
    raw = data['ids'][..., 0].cpu().numpy()
    if not np.array_equal(raw, prior):
        raise ValueError('Child replay did not match original')
    selected, full = {'child':raw}, {'child':raw}
    for name, params in models.items():
        tuned, fixed = [], []
        for b in chunks(data):
            feats = features(b, head, params, name)
            for dest, strength in ((tuned, params['strength']), (fixed, 1.)):
                y = scores(b['gap'], feats, {**params, 'strength': strength})
                dest.append(b['ids'].gather(-1, y.argmax(-1, keepdim=True)).squeeze(-1))
        selected[name] = torch.cat(tuned).cpu().numpy()
        full[name] = torch.cat(fixed).cpu().numpy()
    # Recompute after replacing all future inputs. The complete transformer and
    # the readout must give bit-identical choices through the unchanged prefix.
    sample = tokens[:32, :-1].clone()
    sample[:, 64:] = 0
    check_picks = predict(net, state, arm, sample).cpu().numpy()
    if not np.array_equal(check_picks[:, :64], selected[arm][:32, :64]):
        raise ValueError('Future leakage')
    ref = np.load(src/'test.npy')
    truth = tokens[:, 1:].cpu().numpy()
    masks = population(ref, base, prior, wide)
    stats = dict(windows=len(raw), positions=raw.size, child_bytes=check['zip_bytes'],
                 child_sha256=check['zip_sha256'], verified_prefix_positions=32*64,
                 bundles=bundles, benchmark=bench, inputs=hashes, teacher=info['picks_sha256'],
                 text_donor=int((ref == truth).sum()), fit=fit)
    stats['selected'] = report(selected, ref, truth, masks)
    stats['full'] = report(full, ref, truth, masks)
    print(size, 'changes (selected / full)', {k:(stats['selected'][k]['net'], stats['full'][k]['net'])
                                              for k in selected}, flush=True)
    z = standardized(data, state)
    spike, keep, shift = motion(z, state['links'], 3)
    stats['field'] = dict(rejected=float(1-keep[:, 1:].mean()), fired=float(spike.abs().mean()),
                          changed_vs_history=float((spike != motion(z, state['links'], 2)[0]).float().mean()),
                          shift_rms=float(shift.square().mean().sqrt()))
    pred = selected[arm]
    events = np.select([(pred == ref) & (raw != ref), (pred != ref) & (raw == ref), pred != raw], [1, 2, 3])
    index = int((events != 0).any(1).argmax())
    trace = output/'context.bin'
    render(trace, size, np.load(folder/'points.npy'), {k:v[index:index+1] for k,v in data.items()},
           state, events[index])
    stats['trace'] = dict(window=index, sha256=digest(trace))
    del z, spike, keep, shift
    reachable = (data['ids'].cpu().numpy() == ref[..., None]).any(-1)
    stats['reachable'] = int(reachable.sum())
    stats['persistent_reachable'] = int((reachable & masks[0]).sum())
    stats['persistent'] = int(masks[0].sum())
    stats['rank'] = coverage(data, head, ref)
    print(size, 'reachable', stats['reachable'], stats['rank'], flush=True)
    (output/'results.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, required=True)
    p.add_argument('--states', type=Path, required=True)
    p.add_argument('--children', type=Path, default=Path('out/donors'))
    p.add_argument('--source', type=Path, default=Path('out/rate'))
    p.add_argument('--output', type=Path, default=Path('docs/results/dynamic'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--sizes', nargs='+', choices=['14','32'], default=['32','14'])
    a = p.parse_args()
    torch.set_float32_matmul_precision('highest')
    test, _, hashes = test_data(a.source)
    for size in a.sizes:
        evaluate(a, size, test, hashes)
