"""Direct parent coding with eight-dimensional vector quantization and block error feedback."""
import argparse
import json
from pathlib import Path
import shutil
import struct
import time

import numpy as np
import torch
from safetensors.torch import safe_open

from bundle import digest
from hierarchy_targets import shared
from transfer import DONOR, HASH

MODEL = DONOR/'model.safetensors'
BITS = {'gate_proj': 11, 'up_proj': 12, 'down_proj': 12, 'q_proj': 14, 'k_proj': 14,
        'v_proj': 14, 'o_proj': 14}
EMBED = 'model.embed_tokens.weight'
LIMIT = 300_000_000
MARKERS = (151643, 151644, 151645)


def search_table(book):
    return torch.cat([book.T, -.5*book.square().sum(1, keepdim=True).T]).contiguous().half()


def nearest(x, table):
    query = torch.cat([x, torch.ones_like(x[:, :1])], 1).half()
    return torch.mm(query, table).argmax(1)


@torch.no_grad()
def codebooks(root):
    # A fixed standard normal prior, shared across every projection of a given width.
    torch.manual_seed(656)
    for bits in sorted(set(BITS.values())):
        k = 1 << bits
        center = torch.randn(k, 8, device='cuda')*.9
        for i in range(120):
            samples = torch.randn(16384, 8, device='cuda')
            table = search_table(center)
            ids = torch.cat([nearest(x, table) for x in samples.split(4096)])
            sums = torch.zeros_like(center).index_add_(0, ids, samples)
            counts = torch.zeros_like(center[:, 0]).index_add_(0, ids, torch.ones_like(ids, dtype=torch.float))
            center += (sums-counts[:, None]*center)/(counts[:, None]+(.5+i*.08)*16384/k)
        x = torch.randn(4096, 8, device='cuda')
        idx = nearest(x, search_table(center))
        print('Book', bits, 'MSE', float((x-center[idx]).square().mean()), flush=True)
        np.save(root/f'book{bits}.npy', center.cpu().numpy().astype('<f2'))


def pack(values, bits):
    """Little endian, eight indices per group of bits bytes."""
    a = np.asarray(values).reshape(-1, 8).astype('<u4')
    if not 1 <= bits <= 16 or np.any(a >= 1 << bits):
        raise ValueError('Invalid packed index')
    out = np.empty((len(a), bits), dtype='u1')
    for b in range(bits):
        i, shift = divmod(b*8, bits)
        x = a[:, i] >> shift
        for j in range(i+1, min(8, (b*8+7)//bits+1)):
            x |= a[:, j] << (j*bits-b*8)
        out[:, b] = x
    return out.tobytes()


def butterfly(x):
    original = x.shape
    x = x.reshape(-1, 128)
    for i in range(7):
        a, b = x.reshape(-1, 2, 1 << i).unbind(1)
        x = torch.stack([a+b, a-b], 1)
    return x.reshape(original)


def scale_bytes(x):
    return x.half().cpu().numpy().tobytes()


def rotate(x, sign):
    return butterfly(x*sign)*(128**-.5)


def encode(x, gram, book, bits, passes):
    rows, cols = x.shape
    diag = gram.diagonal().clamp_min(1e-12)
    gain = (diag/x.square().mean(0).clamp_min(1e-12)).pow(.25)
    gain /= gain.log().mean().exp()
    sign = torch.randint(0, 2, (cols,), device=x.device).float()*2-1
    # Balance input activations and weight magnitudes, then mix columns.
    col = (sign/gain).half().float()
    w = rotate(x/col.abs(), sign)
    h = rotate(rotate(gram*col.abs(), sign).T*col.abs(), sign)
    h = (h+h.T)*.5
    h.diagonal().add_(h.diagonal().mean()*.01)
    row = (w.square().mean(1).sqrt()*(128**-.5)).clamp_min(1e-7).half().float()
    w /= row[:, None]*128**.5
    u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    table = search_table(book)
    ids = torch.empty((rows, cols//8), device=x.device, dtype=torch.int32)
    recon = torch.empty_like(w)
    base = w.clone()
    blocks = torch.arange(cols//8, device=x.device)
    # First pass eliminates one 8D vector at a time. Later sweeps revisit
    # each code using the residual projected through the full Gram matrix.
    def inv_blocks(mat):
        return torch.linalg.inv(mat.view(len(blocks), 8, len(blocks), 8)[blocks, :, blocks, :])
    for p in range(passes):
        if p == 0:
            direction = u
        else:
            direction = h
            w = (base-recon) @ h
        inv = inv_blocks(direction)
        for start in range(0, cols, 128):
            end = start+128
            errors = torch.empty_like(w[:, start:end])
            for i in range(start, end, 8):
                sub = w[:, i:i+8]
                cur = recon[:, i:i+8]
                target = sub if p == 0 else cur+sub@inv[i//8]
                idx = nearest(target, table)
                ids[:, i//8] = idx
                update = book[idx]
                e = (update-sub)@inv[i//8] if p == 0 else update-cur
                cur.copy_(update)
                errors[:, i-start:i-start+8] = e
                if p or i+8 < end:
                    j = start if p else i+8
                    w[:, j:end].addmm_(e, direction[i:i+8, j:end], alpha=-1.)
            if end < cols:
                w[:, end:].addmm_(errors, direction[start:end, end:], alpha=-1.)
            if p and start:
                w[:, :start].addmm_(errors, direction[start:end, :start], alpha=-1.)
    # Fit one output scale using the input covariance.
    prediction = butterfly(recon)*col
    y = prediction@gram
    fit = ((x*y).sum(1)/(prediction*y).sum(1).clamp_min(1e-12)).clamp_min(1e-7)
    row = torch.minimum(row*1.4, torch.maximum(row*.6, fit)).half().float()
    restored = (prediction*row[:, None]).bfloat16()
    err = restored.float()-x
    loss = ((err@gram)*err).sum()/((x@gram)*x).sum()
    if not torch.isfinite(loss):
        raise ValueError('Non-finite projection')
    data = scale_bytes(row)+scale_bytes(col)+pack(ids.cpu().numpy(), bits)
    return data, restored, float(loss)


def entries(layout):
    meta = json.loads(layout[8:])
    return sorted([(v['data_offsets'][0]//2, key, v['shape']) for key, v in meta.items() if key != '__metadata__'])


@torch.no_grad()
def projections(root, passes, pure=False):
    target = root/'pure' if pure else root
    target.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if digest(MODEL) != HASH or json.loads((root/'calibration/calibration.json').read_text())['parent'] != HASH:
        raise ValueError('Wrong source model')
    torch.manual_seed(919)
    torch.set_float32_matmul_precision('highest')
    with MODEL.open('rb') as f:
        head = f.read(8)
        layout = head+f.read(int.from_bytes(head, 'little'))
    (target/'layout.bin').write_bytes(layout)
    books = {b: torch.as_tensor(np.load(root/f'book{b}.npy'), device='cuda').float()
             for b in sorted(set(BITS.values()))}
    if pure:
        del books[11]
    report = {}
    with safe_open(MODEL, framework='pt') as source, (target/'projections.bin').open('wb') as dst, (
            target/'reference.bin').open('wb') as ref, (target/'vectors.bf16').open('wb') as vec:
        dst.write(struct.pack('<4sI', b'PVQ1', len(books)))
        for b, book in books.items():
            dst.write(struct.pack('<I', b)+scale_bytes(book))
        for offset, key, shape in entries(layout):
            if key == EMBED:
                continue
            weight = source.get_tensor(key)
            if len(shape) == 1:
                vec.write(weight.view(torch.int16).numpy().tobytes())
                continue
            gram = torch.as_tensor(np.load(root/'calibration'/(shared(key)+'.npy')), device='cuda')
            bits = max(12 if pure else 11, BITS[key.split('.')[-2]])
            data, restored, loss = encode(weight.cuda().float(), gram, books[bits], bits, passes)
            dst.write(struct.pack('<II', offset, bits)+data)
            ref.write(restored.view(torch.int16).cpu().numpy().tobytes())
            report[key] = dict(bits=bits, relative_output_mse=loss, bytes=8+len(data))
            if len(report)%7 == 0 or len(report) < 8:
                print(len(report), key, round(loss, 4), round(time.perf_counter()-start, 2), flush=True)
    (target/'quantization.json').write_text(json.dumps(dict(passes=passes, matrices=report), indent=2)+'\n')


def overhead(files):
    return 22+sum(76+2*len(k) for k in files)


def members(method):
    names = ['layout.bin', 'projections.bin', 'embedding.bin']
    if method in ('pure', 'base'):
        return names+['vectors.bf16']
    if method == 'vectors':
        return names+['parent-kl.bf16']
    if method == 'spike':
        names.append('network.bin')
    return names+['parent-kl.bf16', 'adapter.bin']


def allocation(tokens, room):
    # Markers remain exact. Spend additional bits on the most probable input/output rows.
    def norm(t):
        return t.astype(float)/t.mean()
    score = .5*norm(tokens['frequency'])+.3*norm(tokens['mass'])+.2*norm(tokens['top'])
    score[list(MARKERS)] = -1
    order = np.argsort(-score, kind='stable')
    extra = (room-68-3*len(score))//192-len(score)-len(MARKERS)*15
    if not 0 <= extra < len(score)-len(MARKERS):
        raise ValueError('Unexpected token budget')
    top = extra//5
    bits = np.ones(len(score), dtype=np.uint8)
    bits[order[:extra-2*top]] = 2
    bits[order[:top]] = 4
    bits[list(MARKERS)] = 16
    return bits


@torch.no_grad()
def embedding(root, folder, method):
    names = members(method)
    reserve = sum((folder/k).stat().st_size for k in ['layout.bin', 'projections.bin', 'vectors.bf16'])
    if method == 'spike':
        reserve += (folder/'network.bin').stat().st_size+16+84*12+8*28*12928*2
    room = LIMIT-1-overhead(names)-reserve
    bits = allocation(np.load(root/'calibration/tokens.npz'), room)
    with safe_open(MODEL, framework='pt') as source:
        x = source.get_tensor(EMBED)
        rows, cols = x.shape
        if (rows, cols) != (151936, 1536):
            raise ValueError('Expected Qwen2.5-1.5B embeddings')
        # Uniform scalar levels and row-wise least squares scales.
        levels = {i: torch.arange(1-(1 << i), 1 << i, 2, device='cuda').float() for i in range(1, 5)}
        scales = np.ones(rows, dtype='<f2')
        decoded = torch.empty_like(x)
        offsets = np.cumsum(np.r_[0, bits.astype('i8')]*(cols//8))
        data = np.empty(offsets[-1], dtype='u1')
        for b in (1, 2, 3, 4, 16):
            ids = np.flatnonzero(bits == b)
            for start in range(0, len(ids), 4096):
                take = ids[start:start+4096]
                a = x[take].cuda().float()
                if b == 16:
                    recon = a.bfloat16()
                    raw = recon.view(torch.int16).cpu().numpy().tobytes()
                else:
                    scale = a.square().mean(1, keepdim=True).sqrt().clamp_min(1.e-7)*(.8, .5, .29, .17)[b-1]
                    for _ in range(5):
                        idx = ((a/scale+(1 << b)-1)*.5).round().clamp_(0, (1 << b)-1).long()
                        v = levels[b][idx]
                        scale = ((v*a).sum(1, keepdim=True)/v.square().sum(1, keepdim=True)).clamp_min(1.e-7)
                    scales[take] = scale.flatten().half().cpu().numpy()
                    recon = (scale.half().float()*v).bfloat16()
                    raw = pack(idx.cpu().numpy(), b)
                decoded[take] = recon.cpu()
                data[offsets[take, None]+np.arange(cols*b//8)] = np.frombuffer(raw, dtype='u1').reshape(len(take), -1)
    with (folder/'embedding.bin').open('wb') as f:
        f.write(struct.pack('<4sI', b'EMB1', 0))
        f.write(bits.tobytes()+scales.tobytes())
        for l in levels.values():
            f.write(scale_bytes(l))
        f.write(data.tobytes())
    (folder/'embedding.ref').write_bytes(decoded.view(torch.int16).numpy().tobytes())
    size = (folder/'embedding.bin').stat().st_size
    if size > room or room-size >= cols//8:
        raise ValueError('Invalid embedding size')
    print('Token counts', np.bincount(bits), 'reserved ZIP size', reserve+size+overhead(names), flush=True)


def check_base(folder):
    layout = (folder/'layout.bin').read_bytes()
    with (folder/'parent.safetensors').open('rb') as decoded, (folder/'vectors.bf16').open('rb') as vectors, (
            folder/'embedding.ref').open('rb') as emb, (folder/'reference.bin').open('rb') as ref:
        if decoded.read(len(layout)) != layout:
            raise ValueError('Modified layout')
        for _, key, shape in entries(layout):
            stream = emb if key == EMBED else vectors if len(shape) == 1 else ref
            left = 2*int(np.prod(shape))
            while left:
                size = min(left, 8 << 20)
                expected = stream.read(size)
                if len(expected) != size or decoded.read(size) != expected:
                    raise ValueError('Native reconstruction differs at '+key)
                left -= size
        if any(f.read(1) for f in (decoded, vectors, emb, ref)):
            raise ValueError('Trailing tensor data')
    print('Verified all native weights against encoder', folder, flush=True)


def bases(root, exe, network, pure):
    import subprocess
    folder = root/'pure' if pure else root
    args = [exe, 'recover', '--mode', 'parent', '--dir', folder]
    if not pure:
        shutil.copyfile(network, folder/'network.bin')
        args.extend(['--spike-features', '1'])
    embedding(root, folder, 'pure' if pure else 'spike')
    subprocess.run(args, check=True)
    check_base(folder)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/parent'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--network', type=Path, default=Path('out/family/independent/large/network.bin'))
    p.add_argument('--passes', type=int, choices=[1, 2, 3], default=2)
    p.add_argument('--stage', choices=['all', 'books', 'encode', 'decode'], default='all')
    a = p.parse_args()
    if a.stage in ('all', 'books'):
        codebooks(a.dir)
    for pure in (False, True):
        if a.stage in ('all', 'encode'):
            projections(a.dir, a.passes, pure)
        if a.stage in ('all', 'decode'):
            bases(a.dir, a.exe, a.network, pure)
