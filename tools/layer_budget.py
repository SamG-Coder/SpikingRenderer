"""Move bits into sensitive Qwen projections without changing the parent ZIP budget."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
from safetensors.torch import safe_open
import torch

from bundle import digest
from hierarchy_targets import shared
from parent_vq import EMBED, MODEL, HASH, encode, entries
from transfer_report import read


def raw(x):
    return x.contiguous().view(torch.int16).cpu().numpy().tobytes()


def records(path, layout):
    """Read projection tables once and yield each packed matrix in layout order."""
    with path.open('rb') as f:
        magic, n = struct.unpack('<4sI', f.read(8))
        if magic != b'PVQ1' or n != 3:
            raise ValueError('Expected the three-codebook parent base')
        books = {}
        for _ in range(n):
            bits, = struct.unpack('<I', f.read(4))
            if bits not in (11, 12, 14) or bits in books:
                raise ValueError('Unexpected codebook')
            books[bits] = np.frombuffer(f.read(16 << bits), dtype='<f2').reshape(1 << bits, 8)
        pos = f.tell()
        f.seek(0)
        yield books, f.read(pos)
        for offset, key, shape in entries(layout):
            if key == EMBED or len(shape) != 2:
                continue
            start, bits = struct.unpack('<II', f.read(8))
            if offset != start or bits not in books:
                raise ValueError('Incorrect projection header')
            r, c = shape
            size = 2*(r+c)+r*c//64*bits
            record = f.read(size)
            if len(record) != size:
                raise ValueError('Short projection')
            yield key, (offset, bits, record)
        if f.read(1):
            raise ValueError('Trailing data')


def choose(report):
    """Spend whole bits per eight-weight vector. All MLP grids have equal size."""
    upgrades = {k: 14 for k, v in report.items() if v.get('protected')}
    donors = [k for k, v in report.items() if not v.get('protected') and 'trial_loss' in v]
    cost = sum(14-report[k]['bits'] for k in upgrades)
    if not 0 < cost <= len(donors):
        raise ValueError('Cannot fund protection')
    ordered = sorted(donors, key=lambda k: (report[k]['trial_loss']-report[k]['relative_output_mse'], k))
    result = {**upgrades, **{k: 11 for k in ordered[:cost]}}
    if sum(result[k]-report[k]['bits'] for k in result):
        raise ValueError('Unbalanced transfer')
    return result


def verify(folder, expected, exe):
    subprocess.run([exe, 'recover', '--mode', 'parent', '--dir', folder, '--spike-features', '1'], check=True)
    with safe_open(folder/'parent.safetensors', framework='pt') as decoded:
        if set(decoded.keys()) != set(expected):
            raise ValueError('Missing tensors')
        for key in decoded.keys():
            if hashlib.sha256(raw(decoded.get_tensor(key))).hexdigest() != expected[key]:
                raise ValueError('Reference differs at '+key)
    print('Verified', len(expected), 'tensors against the encoder', flush=True)


def copy_base(source, folder):
    folder.mkdir(parents=True, exist_ok=False)
    for k in ['layout.bin', 'vectors.bf16', 'network.bin', 'embedding.bin']:
        shutil.copyfile(source/k, folder/k)


@torch.inference_mode()
def rebalance(source, folder, exe):
    manifest = read(source/'parent.verify.json')
    if (digest(MODEL) != HASH or digest(source/'parent.safetensors') != manifest['decoded_sha256']
            or read(source/'calibration/calibration.json')['parent'] != HASH):
        raise ValueError('Unexpected original or base')
    copy_base(source, folder)
    layout = (source/'layout.bin').read_bytes()
    stream = records(source/'projections.bin', layout)
    books, header = next(stream)
    tables = {b: torch.tensor(a, device='cuda', dtype=torch.float) for b, a in books.items()}
    report = read(source/'quantization.json')['matrices']
    # Besides the first three MLPs, protect the remaining down projection
    # with the largest measured calibration error.
    extra = max((k for k in report if '.down_proj.' in k and int(k.split('.')[2]) >= 3),
                key=lambda k: report[k]['relative_output_mse'])
    torch.manual_seed(919)
    torch.set_float32_matmul_precision('highest')
    base, alternatives = {}, {}
    with safe_open(MODEL, framework='pt') as original:
        for key, record in stream:
            offset, bits, payload = record
            base[key] = record
            entry = report[key]
            if bits != entry['bits'] or len(payload)+8 != entry['bytes']:
                raise ValueError('Different parent quantization')
            x = original.get_tensor(key)
            protected = '.mlp.' in key and (int(key.split('.')[2]) < 3 or key == extra)
            if not protected and bits != 12:
                # Preserve the random signs of the original encoder.
                torch.randint(0, 2, (x.shape[1],), device='cuda')
                continue
            b = 14 if protected else 11
            gram = torch.as_tensor(np.load(source/'calibration'/(shared(key)+'.npy')), device='cuda')
            payload2, restored, loss = encode(x.cuda().float(), gram, tables[b], b, 2)
            r, c = x.shape
            if r*c != 1536*8960 or payload2[2*r:2*(r+c)] != payload[2*r:2*(r+c)]:
                raise ValueError('Rotation or dimensions differ for '+key)
            entry.update(protected=protected, trial_loss=loss)
            alternatives[key] = (b, payload2, hashlib.sha256(raw(restored)).hexdigest())
            if len(alternatives)%10 == 0:
                print('Tried', len(alternatives), 'projection changes', flush=True)
    changes = choose(report)
    expected = {}
    with safe_open(source/'parent.safetensors', framework='pt') as before, (folder/'projections.bin').open('wb') as dst:
        dst.write(header)
        for _, key, _ in entries(layout):
            if key not in changes:
                expected[key] = hashlib.sha256(raw(before.get_tensor(key))).hexdigest()
            if key not in base:
                continue
            offset, bits, payload = base[key]
            if key in changes:
                bits, payload, expected[key] = alternatives[key]
                if bits != changes[key]:
                    raise ValueError('Different allocation')
            report[key]['selected_bits'] = bits
            dst.write(struct.pack('<II', offset, bits)+payload)
    if (source/'projections.bin').stat().st_size != (folder/'projections.bin').stat().st_size:
        raise ValueError('Budget changed')
    verify(folder, expected, exe)
    meta = dict(source_sha256=manifest['decoded_sha256'], decoded_sha256=digest(folder/'parent.safetensors'),
                extra=extra, changes=changes, matrices=report)
    (folder/'plan.json').write_text(json.dumps(meta, indent=2)+'\n')
    print('Changed', len(changes), 'projections including', extra, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('out/parent'))
    p.add_argument('--dir', type=Path, default=Path('out/layers/shift'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    a = p.parse_args()
    rebalance(a.source, a.dir, a.exe)
