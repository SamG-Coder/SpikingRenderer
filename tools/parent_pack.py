"""Build complete direct-parent ZIPs and verify an isolated native recovery."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from bundle import digest
from parent_vq import check_base, members, overhead, LIMIT
from spike_update import verify_trial

METHODS = ('base', 'pure', 'vectors', 'direct', 'spike')


def location(root, method):
    folder = root if method == 'base' else root/method
    name = 'parent' if method in ('base', 'pure') else 'parent-kl' if method == 'vectors' else 'parent-kl-adapter'
    return folder/(name+'.safetensors')


def verify_vectors(base, folder):
    from safetensors.torch import safe_open
    import torch
    from parent_vq import entries
    layout = (base/'layout.bin').read_bytes()
    vec = bytearray()
    with safe_open(base/'parent.safetensors', framework='pt') as a, safe_open(
            folder/'parent-kl.safetensors', framework='pt') as b:
        for _, key, shape in entries(layout):
            if len(shape) == 1:
                vec.extend(b.get_tensor(key).view(torch.int16).numpy().tobytes())
            elif not torch.equal(a.get_tensor(key), b.get_tensor(key)):
                raise ValueError('Matrix changed in vector control')
    if vec != (folder/'parent-kl.bf16').read_bytes():
        raise ValueError('Bad vectors')


def pack(root, method, exe):
    path = location(root, method)
    folder = path.parent
    base = root/'pure' if method in ('pure', 'vectors') else root
    names = members(method)
    command = [exe.resolve(), 'recover', '--mode', 'parent']
    if method in ('base', 'pure'):
        if (folder/'plan.json').is_file():
            # Layer experiments verify all tensor hashes before writing the plan.
            if digest(path) != json.loads((folder/'plan.json').read_text())['decoded_sha256']:
                raise ValueError('Changed layer experiment base')
        else:
            check_base(folder)
    else:
        log = json.loads((folder/'training.json').read_text())
        if log['base_sha256'] != digest(base/'parent.safetensors') or log['method'] != method:
            raise ValueError('Incorrect base')
        for k in names:
            if k not in ('adapter.bin', 'parent-kl.bf16'):
                shutil.copyfile(base/k, folder/k)
        command += ['--distilled', '1']
        if method != 'vectors':
            command += ['--adapter', '1']
        subprocess.run(command+['--dir', folder], check=True)
        if method == 'vectors':
            verify_vectors(base, folder)
        else:
            verify_trial(folder, base, mode='parent')
    expected = digest(path)
    files = {k: (folder/k).stat().st_size for k in names}
    total = sum(files.values())
    if total+overhead(names) >= LIMIT:
        raise ValueError('Exceeded budget')
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        d = Path(tmp).resolve()
        archive = d/'weights.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED) as z:
            for k in names:
                z.write(folder/k, k)
        if archive.stat().st_size != total+overhead(names):
            raise ValueError('Incorrect ZIP overhead')
        with zipfile.ZipFile(archive) as z:
            z.extractall(d/'model')
        subprocess.run(command+['--dir', 'model'], check=True, cwd=d)
        if digest(d/'model'/path.name) != expected:
            raise ValueError('Isolated decode differs')
        archive.replace(path.with_suffix('.zip'))
    report = dict(method=method, files=files, payload_bytes=total, decoded_sha256=expected,
                  zip_bytes=path.with_suffix('.zip').stat().st_size, zip_sha256=digest(path.with_suffix('.zip')))
    path.with_suffix('.verify.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Verified', report, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/parent'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    a = p.parse_args()
    for m in a.methods:
        pack(a.dir, m, a.exe)
