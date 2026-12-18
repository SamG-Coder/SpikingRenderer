"""Causal candidate scoring. No labels, donor states or training text at inference."""
import ctypes
from functools import lru_cache
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

MODES = {'uniform': 0, 'current': 1, 'history': 2, 'reject': 3}
ARMS = ('cheap', 'cells', *MODES, 'single', 'pooled', 'shuffle', 'analog')
CELLS = 28


@lru_cache(maxsize=1)
def kernel():
    name = {'win32': 'SpikeMotion.dll', 'darwin': 'libSpikeMotion.dylib'}.get(sys.platform, 'libSpikeMotion.so')
    fn = ctypes.CDLL(str(Path(__file__).resolve().parents[1]/'build'/name)).sr_motion
    ptr = ctypes.c_void_p
    fn.argtypes = [ptr, ptr, *([ctypes.c_int]*4), ptr, ptr, ptr, ptr]
    fn.restype = ctypes.c_int
    return fn


def reference(x, links, mode):
    """Readable implementation of src/dynamic.cu, including window reset."""
    total = torch.zeros_like(x)
    weight = torch.zeros_like(x)
    for j in links.long().T:
        d = x[..., j.clamp_min(0)]-x
        w = (j >= 0).float()
        if mode:
            w = w/(1+d*d)
        total += w*d
        weight += w
    shift = .5*total/weight.clamp_min(1e-6)
    drive = x+shift
    keep = torch.zeros_like(x)
    if mode == 2:
        keep[:, 1:] = 1
    elif mode == 3:
        keep[:, 1:] = (drive[:, 1:]-drive[:, :-1]).abs() <= 1
    pulse = torch.zeros_like(x)
    v = torch.zeros_like(x[:, 0])
    for t in range(x.shape[1]):
        v = drive[:, t]+.75*v*keep[:, t]
        spike = v.abs() >= .8
        pulse[:, t] = v.sign()*spike
        v = v.masked_fill(spike, 0)
    return pulse, keep, shift


def motion(x, links, mode):
    if (x.ndim != 3 or x.dtype != torch.float32 or links.dtype != torch.int32
            or links.shape != (x.shape[-1], 4) or x.device != links.device
            or mode not in MODES.values()):
        raise ValueError('Invalid field')
    if not x.is_cuda:
        return reference(x, links, mode)
    x, links = x.contiguous(), links.contiguous()
    out = tuple(torch.empty_like(x) for _ in range(3))
    with torch.cuda.device(x.device):
        err = kernel()(x.data_ptr(), links.data_ptr(), *x.shape, mode,
                       *(v.data_ptr() for v in out), torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f'CUDA motion launch failed ({err})')
    return out


def context(data, vectors):
    """Candidate cues available before the next token is revealed."""
    ids, inputs, gap = data['ids'], data['inputs'], data['gap']
    t = torch.arange(inputs.shape[1], device=ids.device)
    age = (t[:, None]-t[None, :]).unsqueeze(1)
    seen = (ids[..., None] == inputs[:, None, None, :]) & (age >= 0)
    count = seen.float().sum(-1).log1p()
    recent = (seen*torch.exp(-age.clamp_min(0)/12)).sum(-1).log1p()
    # A prior instance of the current token followed by this candidate.
    starts = inputs[..., None] == inputs[:, None, :-1]
    bigram = (seen[..., 1:] & starts.unsqueeze(-2)).float().sum(-1).log1p()
    norm = vectors.norm(dim=-1)
    same = (ids == inputs[..., None]).float()
    lexical = torch.stack([count, recent, bigram, same, norm, ids.float().log1p()], -1)
    cues = torch.cat([data['lens'], lexical], -1)
    cues = cues-cues[..., :1, :]
    difficulty = (-data['mass']).clamp_max(6)
    return torch.cat([gap[..., None], (gap*difficulty)[..., None], cues,
                      cues*difficulty[..., None]], -1)


def mode_of(arm):
    if arm not in ARMS:
        raise ValueError('Unknown readout')
    return MODES.get(arm, MODES['reject'])


def features(data, head, state, arm):
    vectors = head[data['ids']].float()
    cheap = context(data, vectors)
    if arm == 'cheap':
        return cheap
    x = data['x'].float()
    basis = F.one_hot(state['cell'].long(), CELLS).float()
    v = vectors-vectors[..., :1, :]
    evidence = v*x.unsqueeze(-2)
    cells = evidence@basis
    if arm == 'cells':
        return torch.cat([cheap, cells], -1)
    z = ((x-state['mean'])/state['std']).clamp(-4, 4)
    spike, _, shift = motion(z, state['links'], mode_of(arm))
    if arm == 'analog':
        spike = z+shift
    gate = spike.unsqueeze(-2)
    return torch.cat([cheap, cells, (evidence*gate)@basis,
                      (v*state['std']*gate)@basis], -1)


def scores(gap, feats, state):
    # The raw gap has coefficient one. strength=0 restores the original top-1.
    delta = (feats/state['scale']).clamp(-6, 6)@state['weights']
    return gap+state['strength']*delta


def picks(data, head, state, arm):
    logits = scores(data['gap'], features(data, head, state, arm), state)
    return data['ids'].gather(-1, logits.argmax(-1, keepdim=True)).squeeze(-1)
