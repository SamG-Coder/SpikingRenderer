"""Build a deterministic, row-aligned BF16 donor from four Qwen sizes."""
import argparse
import concurrent.futures
import hashlib
import json
import random
import struct
import subprocess
from pathlib import Path


MODELS = {
    '0.5B': Path('models/qwen2.5-0.5b-instruct.safetensors'),
    '1.5B': Path('models/qwen2.5-1.5b-instruct/model.safetensors'),
    '3B': ('aa8e72537993ba99e69dfaafa59ed015b17504d1', 2),
    '7B': ('a09a35458c702b33eeacc393d103063234e8bc28', 4),
}
PROJECTIONS = ('self_attn.q_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.down_proj')


def read(path, start, length):
    if isinstance(path, Path):
        with path.open('rb') as f:
            f.seek(start)
            data = f.read(length)
    else:
        end = start + length - 1
        # Bound each download even if a mirror ignores Range. Check the actual
        # returned offset as well as the size before interpreting the bytes.
        data = subprocess.check_output([
            'curl', '--silent', '--show-error', '--location', '--fail', '--retry', '3',
            '--max-time', '90', '--max-filesize', str(length), '--range', f'{start}-{end}',
            '--write-out', '%{response_code} %header{content-range}', path])
        if not data[length:].startswith(f'206 bytes {start}-{end}/'.encode()):
            raise ValueError(f'Invalid Content-Range for {path} at {start}')
        data = data[:length]
    if len(data) != length:
        raise ValueError('Truncated sample')
    return data


def header(path):
    block = read(path, 0, 65536)
    size, = struct.unpack_from('<Q', block)
    if not 2 <= size <= len(block)-8:
        raise ValueError('Missing safetensors header')
    return [(name, (path, size+8, tensor)) for name, tensor in json.loads(block[8:size+8]).items()
            if name != '__metadata__']


def select(tensors):
    depth = 1 + max(int(k.split('.')[2]) for k in tensors if k.startswith('model.layers.'))
    layers = [round(i*(depth-1)/7) for i in range(8)]
    return ['model.embed_tokens.weight'] + [
        f'model.layers.{i}.{name}.weight' for i in layers for name in PROJECTIONS]


def sample(key, source, rng, budget=524288):
    path, base, t = source
    rows, cols = t['shape']
    lo, hi = t['data_offsets']
    if (t['dtype'] != 'BF16' or cols % 128 or not 0 < cols <= budget or
            rows <= 0 or hi-lo != 2*rows*cols or lo < 0):
        raise ValueError(f'Incompatible matrix {key}')
    count = min(rows, budget//cols)
    first = rng.randrange(rows-count+1)
    return dict(key=key, start=base+lo+first*cols*2, first_row=first,
                shape=[count, cols], bytes=2*count*cols, source=path)


def build(root):
    rng = random.Random(482)
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for name, entry in MODELS.items():
            paths = [entry] if isinstance(entry, Path) else [
                f'https://huggingface.co/Qwen/Qwen2.5-{name}-Instruct/resolve/{entry[0]}/'
                f'model-{i+1:05d}-of-{entry[1]:05d}.safetensors' for i in range(entry[1])]
            tensors = dict(item for part in pool.map(header, paths) for item in part)
            for key in select(tensors):
                records.append(sample(name+'.'+key, tensors[key], rng))
        offset = 0
        layout = {}
        for r in records:
            end = offset+r['bytes']
            layout[r['key']] = dict(dtype='BF16', shape=r['shape'], data_offsets=[offset, end])
            offset = end
        blob = json.dumps(layout, separators=(',', ':')).encode()
        blob += b' ' * (-len(blob) % 8)
        root.mkdir(parents=True, exist_ok=True)
        target = root/'sample.safetensors'
        tmp = root/'sample.part'
        with tmp.open('wb') as out:
            out.write(struct.pack('<Q', len(blob)))
            out.write(blob)
            def fetch(r):
                return read(r['source'], r['start'], r['bytes'])
            for i, (r, data) in enumerate(zip(records, pool.map(fetch, records)), 1):
                r['sha256'] = hashlib.sha256(data).hexdigest()
                r['source'] = str(r['source']).replace('\\', '/')
                out.write(data)
                if i % 33 == 0:
                    print(i, r['key'], flush=True)
        with tmp.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        reference = Path(__file__).resolve().parents[1]/'docs/results/family/sample.json'
        if reference.exists() and digest != json.loads(reference.read_text())['sha256']:
            raise ValueError('Sample differs from published digest')
        tmp.replace(target)
        report = dict(sha256=digest, values=offset//2, slices=records)
        (root/'sample.json').write_text(json.dumps(report, indent=2)+'\n')
        print(target, digest, offset//2, 'weights', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=Path('out/family'))
    build(parser.parse_args().dir)
