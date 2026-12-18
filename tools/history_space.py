"""Fit a three-dimensional channel map to training gradients, then share updates within cells."""
import numpy as np
import torch
from safetensors.torch import load_file

from bundle import digest
from transfer_report import read

CELL_SIZE = 16
SHARE = .75
ANCHOR = .10


def unit(x):
    return x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-20)


def learn_xyz(points, velocity):
    """Best rank-three least squares embedding of direction and anchored base XYZ.

    Each matrix has its own factor basis. Comparing raw gradients across
    matrices would give unrelated coordinates the same meaning.
    """
    if len(points) != len(velocity) or points.shape[1] != 3 or not np.isfinite(velocity).all():
        raise ValueError('Invalid training field')
    origin = points.mean(0)
    p = points-origin
    radius = np.sqrt((p*p).sum()/len(p))
    if radius == 0 or not np.any(velocity):
        return points.copy(), 0.
    x = np.column_stack([unit(velocity), ANCHOR*(p/radius).clip(-3, 3)])
    x -= x.mean(0)
    eig, basis = np.linalg.eigh(x.T@x)
    y = x@basis[:, -3:]
    # Resolve arbitrary PCA sign and orientation by fitting a rigid alignment
    # to the base cloud. Retain its centroid and RMS radius for rendering.
    u, _, vt = np.linalg.svd(y.T@p)
    y = y@(u@vt)
    y *= radius/max(np.sqrt((y*y).sum()/len(y)), 1e-20)
    return origin+y, float(eig[-3:].sum()/max(eig.sum(), 1e-20))


def partition(points, size=CELL_SIZE):
    """Equal population k-d leaves. Split the widest-variance axis at each node."""
    if size < 1 or not len(points) or len(points) % size:
        raise ValueError('Incomplete spatial cell')
    labels = np.zeros(len(points), dtype='i')

    def cut(ids, first):
        count = len(ids)//size
        if count == 1:
            labels[ids] = first
            return
        axis = points[ids].var(0).argmax()
        ordered = ids[np.argsort(points[ids, axis], kind='stable')]
        mid = count//2
        cut(ordered[:mid*size], first)
        cut(ordered[mid*size:], first+mid)
    cut(np.arange(len(points)), 0)
    return labels


def conflict(labels, velocity):
    totals = np.zeros((int(labels.max())+1, velocity.shape[1]))
    np.add.at(totals, labels, velocity)
    weight = np.bincount(labels, weights=np.linalg.norm(velocity, axis=1))
    length = np.linalg.norm(totals, axis=1)
    scores = 1-np.divide(length, weight, out=np.ones_like(length), where=weight>0)
    return scores.clip(0, 1), float(1-length.sum()/weight.sum()) if weight.sum() else 0.


def refine(labels, velocity):
    """Split up to one quarter of leaves into two opposing gradient populations."""
    out = labels.copy()
    scores, _ = conflict(labels, velocity)
    next_id = len(scores)
    for k in np.argsort(-scores, kind='stable')[:len(scores)//4]:
        if scores[k] < .4:
            break
        ids = np.flatnonzero(labels == k)
        u = unit(velocity[ids])
        i, j = np.unravel_index((u@u.T).argmin(), (len(ids), len(ids)))
        if u[i]@u[j] >= 0:
            continue
        centroids = u[[i, j]]
        for _ in range(8):
            groups = (u@centroids.T).argmax(1)
            if np.bincount(groups, minlength=2).min() < 2:
                break
            centroids = unit(np.stack([u[groups == t].sum(0) for t in (0, 1)]))
        else:
            out[ids[groups == 1]] = next_id
            next_id += 1
    return out


class Neighborhood:
    def __init__(self, labels, device):
        counts = np.bincount(labels)
        if not len(counts) or not counts.all():
            raise ValueError('Non-contiguous neighborhoods')
        self.ids = torch.tensor(labels, device=device, dtype=torch.long)
        self.counts = torch.tensor(counts[:, None], device=device, dtype=torch.float32)
        self.observed = None

    def __call__(self, g):
        # Gradients are with respect to emitted output factors. Signed routing
        # to the original synapses occurs after this operation.
        if self.observed is None:
            self.observed = torch.zeros_like(g)
        self.observed.sub_(g.detach())
        total = g.new_zeros(len(self.counts), g.shape[1])
        total.index_add_(0, self.ids, g)
        mean = (total/self.counts)[self.ids]
        return torch.lerp(g, mean, SHARE)


def install(a, first, path, readout, layout, method):
    features = load_file(first/'velocity.safetensors')
    point_file = a.debug/'channels.fp16'
    meta = read(a.debug/'capture.json')
    if (digest(point_file) != meta['positions'] or digest(a.children/'base'/'spikes.bin') != meta['spikes']
            or digest(a.children/'base'/'rate.safetensors') != meta['base']):
        raise ValueError('Changed channel identities')
    points = np.fromfile(point_file, '<f2').reshape(-1, 3).astype('d')
    names = {v['data_offsets'][0]//2:k for k,v in layout.items() if k != '__metadata__'}
    rng = np.random.default_rng(37)
    cursor = 0
    groups, fields = [], []
    for offset, _, module in readout.layers:
        n, m = len(module.row[0]), len(module.col[0])
        p = points[cursor:cursor+n]
        cursor += n+m
        v = features[str(offset)].numpy().astype('d')
        if v.shape != (n, module.left.shape[1]):
            raise ValueError('Wrong response shape')
        new, explained = learn_xyz(p, v)
        base = partition(p)
        learned = partition(new)
        refined = refine(learned, v)
        if method == 'xyz':
            label = base
        elif method == 'velocity':
            label = learned
        elif method == 'split':
            label = refined
        elif method == 'shuffled':
            label = rng.permutation(refined)
        else:
            raise ValueError('Unknown spatial treatment')
        module.row_hook = Neighborhood(label, module.left.device)
        scores, rate = conflict(label, v)
        initial, _ = conflict(base, v)
        groups.append(dict(key=names[offset], rows=n, cells=int(label.max()+1), explained=explained,
                           fit_conflict=rate))
        fields.append(np.column_stack([p, new, initial[base], scores[label], label, np.linalg.norm(v, axis=1)]))
    if cursor != len(points) or len(groups) != len(features):
        raise ValueError('Incomplete channel map')
    np.save(path/'field.npy', np.concatenate(fields).astype('<f4'))
    return dict(method=method, share=SHARE, anchor=ANCHOR, cell_size=CELL_SIZE,
                cells=sum(g['cells'] for g in groups), groups=groups)


def finish(readout, spatial, path):
    # Out-of-pass check. Does the alignment persist on subsequent gradients?
    later = []
    for group, (_, _, module) in zip(spatial['groups'], readout.layers, strict=True):
        hook = module.row_hook
        labels = hook.ids.cpu().numpy()
        v = hook.observed.cpu().numpy().astype('d')
        scores, group['later_conflict'] = conflict(labels, v)
        later.append(scores[labels])
    np.save(path/'later.npy', np.concatenate(later).astype('<f4'))
    for metric in ('fit_conflict', 'later_conflict', 'explained'):
        spatial[metric] = float(np.average([g[metric] for g in spatial['groups']],
                                           weights=[g['rows'] for g in spatial['groups']]))
