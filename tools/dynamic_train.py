"""Fit context-dependent spike readouts using four disjoint sets of training windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from bundle import digest
from dynamic import ARMS, CELLS, features
from dynamic_capture import TOP, TAPS
from history_space import learn_xyz, partition, unit
from spike_update import read_features
from transfer_report import read

STRENGTHS = (0., .25, .5, .75, 1., 1.25, 1.5)
WIDTH = 896


def anchors(base, debug):
    """Only the base encoder positions enter here, never the diagnostic gradients."""
    meta = read(debug/'capture.json')
    path = debug/'channels.fp16'
    if digest(path) != meta['positions'] or digest(base/'spikes.bin') != meta['spikes']:
        raise ValueError('Channel capture changed')
    layout = json.loads((base/'layout.bin').read_bytes()[8:])
    key = 'model.layers.23.mlp.down_proj.weight'
    offset = layout[key]['data_offsets'][0]//2
    points = np.fromfile(path, '<f2').reshape(-1, 3)
    pos, xyz = 0, None
    for start, (keys, _) in read_features(base/'spikes.bin').items():
        if start == offset:
            xyz = points[pos:pos+WIDTH].astype('d')
        pos += len(keys)
    if xyz is None or pos != len(points) or layout[key]['shape'][0] != WIDTH:
        raise ValueError('Unknown residual channel layout')
    return xyz


def chunks(data, batch=16):
    for i in range(0, len(data['ids']), batch):
        yield {k:v[i:i+batch] for k,v in data.items()}


def directions(data, head, mean, std):
    """Negative CE gradient for channel gain conditioned on 16 context coordinates."""
    rng = np.random.default_rng(306)
    proj = torch.tensor(rng.choice([-1., 1.], (WIDTH, 16)), device=head.device,
                        dtype=torch.float32)/np.sqrt(WIDTH).item()
    if len(data['x']) % 4:
        raise ValueError('Expected four equal shards')
    folds = []
    for part in chunks(data, len(data['ids'])//4):
        total = head.new_zeros(WIDTH, 16, dtype=torch.float32)
        for b in chunks(part):
            x = b['x'].float()
            z = ((x-mean)/std).clamp(-4, 4)
            hit = b['ids'] == b['teacher'].unsqueeze(-1)
            err = hit.float()-b['gap'].softmax(-1)*hit.any(-1, keepdim=True)
            grad = x*(head[b['ids']].float()*err.unsqueeze(-1)).sum(-2)
            total += grad.flatten(0, 1).T@(z.flatten(0, 1)@proj)
        folds.append(total.cpu().double().numpy())
    return np.stack(folds)


def graph(xyz, folds):
    """Keep up to four of the nearest 16 neighbours with positive cosine in every fold."""
    layers = np.stack([unit(v) for v in folds])
    learned, explained = learn_xyz(xyz, layers.mean(0))
    dist = ((learned[:, None]-learned[None, :])**2).sum(-1)
    np.fill_diagonal(dist, np.inf)
    nearest = dist.argsort(1, kind='stable')[:, :16]
    valid = np.all((layers[:, :, None]*layers[:, nearest]).sum(-1) > 0, axis=0)
    links = np.full((len(xyz), 4), -1, dtype='i')
    for row, (ids, good) in enumerate(zip(nearest, valid)):
        take = ids[good][:4]
        links[row, :len(take)] = take
    return learned, links, dict(variance=explained, accepted=int(valid.sum()), possible=valid.size,
                                links=int((links >= 0).sum()), isolated=int((links < 0).all(1).sum()))


def permute(links):
    # Relabel source and destination together, retaining the topology and degree distribution.
    p = np.random.default_rng(917).permutation(len(links))
    shuffled = np.empty_like(links)
    shuffled[p] = np.where(links < 0, -1, p[links])
    return shuffled


def maps(data, head, xyz, folder):
    x = data['x'].float()
    std, mean = torch.std_mean(x, (0, 1))
    std = std.clamp_min(1.e-5)
    del x
    folds = directions(data, head, mean, std)
    labels = partition(xyz, WIDTH//CELLS)
    common = dict(mean=mean, std=std, cell=torch.tensor(labels, device=head.device))
    graphs, stats = {}, {}
    for key, subset in [('single', folds[:1]), ('pooled', folds.mean(0, keepdims=True)), ('reject', folds)]:
        pts, links, stats[key] = graph(xyz, subset)
        graphs[key] = torch.tensor(links, device=head.device)
        if key == 'reject':
            graphs['shuffle'] = torch.tensor(permute(links), device=head.device)
            np.save(folder/'points.npy', pts)
    return common, graphs, stats


def fit(train, val, head, state, arm):
    # Refit every arm from scratch under the same regularization, including the cheap control.
    def extract(data):
        return torch.cat([features(b, head, state, arm) for b in chunks(data)]).flatten(0, 1)

    feats = extract(train)
    hits = (train['ids'] == train['teacher'][..., None]).flatten(0, 1)
    allowed = hits.any(-1)
    target = hits[allowed].long().argmax(-1)
    gap = train['gap'].flatten(0, 1)[allowed]
    feats = feats[allowed]
    scale = feats.square().mean((0, 1)).sqrt().clamp_min(1e-6)
    feats.div_(scale).clamp_(-6, 6)
    weights = feats.new_zeros(feats.shape[-1], requires_grad=True)
    solver = torch.optim.LBFGS([weights], max_iter=80, history_size=15, line_search_fn='strong_wolfe')

    def loss():
        solver.zero_grad()
        score = gap+feats@weights
        value = F.cross_entropy(score, target)+.003*weights.square().sum()
        value.backward()
        return value

    solver.step(loss)
    weights = weights.detach()
    if not torch.isfinite(weights).all():
        raise ValueError('Nonfinite readout')
    val_x = (extract(val)/scale).clamp(-6, 6)
    change = (val_x@weights).view_as(val['gap'])
    counts = []
    for s in STRENGTHS:
        slot = (val['gap']+s*change).argmax(-1, keepdim=True)
        counts.append(int((val['ids'].gather(-1, slot).squeeze(-1) == val['teacher']).sum()))
    best = STRENGTHS[int(np.argmax(counts))]
    train_count = int(((gap+feats@weights).argmax(-1) == target).sum())
    model = dict(**state, weights=weights, scale=scale, strength=weights.new_tensor([best]))
    return model, dict(training_full=train_count, validation_by_strength=counts, selected=best,
                       coefficients=len(weights), iterations=solver.state[solver.param_groups[0]['params'][0]]['n_iter'])


def run(a, size):
    folder = a.dir/size
    meta = read(folder/'inputs.json')
    decoded = a.cache/('spike_'+size+'.safetensors')
    if digest(decoded) != meta['child'] or meta['top'] != TOP or meta['taps'] != list(TAPS):
        raise ValueError('Changed capture')
    head = load_file(decoded, device='cuda')['model.embed_tokens.weight']
    data = {}
    for name in ('train', 'val'):
        path = folder/(name+'.safetensors')
        if digest(path) != meta[name]['sha256']:
            raise ValueError('Changed split')
        data[name] = load_file(path, device='cuda')
    xyz = anchors(a.children/'base', a.debug)
    common, graphs, stats = maps(data['train'], head, xyz, folder)
    print(size, stats, flush=True)
    results = {}
    for arm in ARMS:
        if arm == 'cheap':
            state = {}
        elif arm == 'cells':
            state = dict(cell=common['cell'])
        else:
            state = dict(**common, links=graphs.get(arm, graphs['reject']))
        model, r = fit(data['train'], data['val'], head, state, arm)
        path = folder/(arm+'.safetensors')
        save_file(model, path, metadata=dict(arm=arm, version='1', child=meta['child']))
        results[arm] = dict(**r, sha256=digest(path))
        print(size, arm, r, flush=True)
    result = dict(inputs=meta, graphs=stats, strengths=STRENGTHS, arms=results,
                  points_sha256=digest(folder/'points.npy'))
    (folder/'fit.json').write_text(json.dumps(result, indent=2)+'\n', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--debug', type=Path, default=Path('out/debug'))
    p.add_argument('--children', type=Path, default=Path('out/donors'))
    p.add_argument('--sizes', nargs='+', choices=['14','32'], default=['32','14'])
    a = p.parse_args()
    torch.set_float32_matmul_precision('highest')
    for size in a.sizes:
        run(a, size)
