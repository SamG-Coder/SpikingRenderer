"""Package exactly one reconstruction and verify a clean decode against the local checkpoint."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path


def files(mode):
    if mode == 'rate-kl-adapter':
        return files('rate-kl') + ['adapter.bin']
    if not re.fullmatch(r'dual|(?:(?:pair|flat)[4-8]|(?:spatial|scalar)[7-9]|neuron|pulse|direct|static|bits|local|tuned|rate)(?:-kl)?', mode):
        raise ValueError(f'Unknown bundle mode {mode}')
    base = mode.removesuffix('-kl')
    paths = ['layout.bin', 'seed.txt', mode+'.bf16' if mode != base else 'vectors.bf16']
    if base in ('neuron','pulse','direct','static','bits','local','tuned','rate'):
        return paths + [base+'.nrn'] + (['network.bin'] if base!='direct' else [])
    if base.startswith(('spatial', 'scalar')):
        return paths + [base+'.asd'] + (['network.bin'] if base.startswith('spatial') else [])
    if not mode.startswith('flat'):
        paths += ['network.bin', 'xyz.fp16', 'order/network.bin', 'order/xyz.fp16']
    if base != 'dual':
        paths += [base[:4]+'.scale', base+'.book', base+'.codes']
    return paths


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def bundle(root, mode, exe, *, deflate_layout=False):
    paths = files(mode)
    total = sum((root / name).stat().st_size for name in paths)
    checkpoint = mode + '.safetensors'
    expected = digest(root / checkpoint)
    output = root / (mode + '.zip')
    with tempfile.TemporaryDirectory(dir=root) as temp:
        scratch = Path(temp)
        archive = scratch / 'test.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED) as z:
            for name in paths:
                method = zipfile.ZIP_DEFLATED if deflate_layout and name == 'layout.bin' else zipfile.ZIP_STORED
                z.write(root / name, name, compress_type=method)
        with zipfile.ZipFile(archive) as z:
            z.extractall(scratch / 'bundle')
        base = mode.removesuffix('-adapter')
        command = [exe, 'recover', '--dir', 'bundle', '--mode', base.removesuffix('-kl')]
        if base.endswith('-kl'):
            command += ['--distilled', '1']
        if mode != base:
            command += ['--adapter', '1']
        subprocess.run(command, check=True, cwd=scratch)
        actual = digest(scratch / 'bundle' / checkpoint)
        if expected != actual:
            raise RuntimeError(f'{mode} differs after clean decode')
        os.replace(archive, output)
    report = dict(mode=mode, files=paths, payload_bytes=total, zip_bytes=output.stat().st_size,
                  zip_sha256=digest(output), decoded_sha256=actual)
    output.with_suffix('.verify.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=Path('out/dual'))
    parser.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    parser.add_argument('--modes', nargs='+', required=True)
    args = parser.parse_args()
    for mode in args.modes:
        bundle(args.dir.resolve(), mode, args.exe.resolve())
