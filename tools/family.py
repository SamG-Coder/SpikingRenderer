"""Compare independent and shared networks on two complete Qwen checkpoints."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from bundle import bundle, digest, files
from family_sample import MODELS, build


def encode(folder, exe, options, plan=None):
    folder.mkdir(parents=True, exist_ok=False)
    if plan:
        shutil.copyfile(plan, folder/'plan.bin')
    subprocess.run([exe, 'rate', '--dir', folder, '--color', 'tensor', *options], check=True)
    for i, key in enumerate(options):
        if key == '--network':
            shutil.copyfile(options[i+1], folder/'network.bin')
    subprocess.run([exe, 'recover', '--dir', folder, '--mode', 'rate'], check=True)
    bundle(folder.resolve(), 'rate', exe.resolve())


def inspect(folder):
    result = json.loads((folder/'rate.verify.json').read_text())
    if (digest(folder/'rate.zip') != result['zip_sha256'] or
            (folder/'rate.zip').stat().st_size != result['zip_bytes'] or
            digest(folder/'rate.safetensors') != result['decoded_sha256']):
        raise RuntimeError(f'Invalid standalone archive or checkpoint in {folder}')
    result['network_sha256'] = digest(folder/'network.bin')
    result['stream_bytes'] = (folder/'rate.nrn').stat().st_size
    return result


def pair(path, small, large, shared, exe):
    folders = dict(small=small, large=large)
    info = {key: inspect(folder) for key, folder in folders.items()}
    if shared and info['small']['network_sha256'] != info['large']['network_sha256']:
        raise ValueError('Networks differ')
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        scratch = Path(tmp)
        archive = scratch/path.name
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED) as z:
            if shared:
                z.write(small/'network.bin', 'network.bin')
            for key, folder in folders.items():
                for f in files('rate'):
                    if not (shared and f == 'network.bin'):
                        z.write(folder/f, key+'/'+f)
        with zipfile.ZipFile(archive) as z:
            z.extractall(scratch)
        for key in folders:
            command = [exe, 'recover', '--dir', key, '--mode', 'rate']
            if shared:
                command += ['--network', 'network.bin']
            subprocess.run(command, cwd=scratch, check=True)
            if digest(scratch/key/'rate.safetensors') != info[key]['decoded_sha256']:
                raise RuntimeError(f'Pair recovery differs for {key}')
        archive.replace(path)
    return dict(zip_bytes=path.stat().st_size, zip_sha256=digest(path), models=info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=Path('out/family'))
    parser.add_argument('--source', type=Path, default=Path('out/rate'))
    parser.add_argument('--transfer', type=Path, default=Path('out/transfer'))
    parser.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    parser.add_argument('--stage', choices=['all', 'independent', 'sample', 'shared', 'pair'], default='all')
    args = parser.parse_args()
    root, exe = args.dir, args.exe.resolve()
    large = root/'independent'/'large'
    mixed = root/'mixed'
    config = ['--model', MODELS['1.5B'], '--quantum', '.001']
    if args.stage in ('all', 'independent'):
        encode(large, exe, config)
    if args.stage in ('all', 'sample'):
        build(root)
    if args.stage in ('all', 'shared'):
        sample = root/'sample.safetensors'
        if digest(sample) != json.loads((root/'sample.json').read_text())['sha256']:
            raise ValueError('Training sample has changed')
        encode(mixed/'small', exe, ['--donor', sample, '--targets', args.source/'targets.safetensors'],
               args.source/'plan.bin')
        encode(mixed/'large', exe, config+['--network', mixed/'small'/'network.bin'])
    if args.stage in ('all', 'pair'):
        pairs = {}
        for name, small, big in [('independent', args.source, large),
                                 ('parent', args.transfer/'donor', large),
                                 ('mixed', mixed/'small', mixed/'large')]:
            trial = pair(root/(name+'.zip'), small, big, name != 'independent', exe)
            pairs[name] = trial
            trial['saved_bytes'] = pairs['independent']['zip_bytes'] - trial['zip_bytes']
            for key in ('large', 'small'):
                if trial['models'][key]['decoded_sha256'] != pairs['independent']['models'][key]['decoded_sha256']:
                    raise RuntimeError('Models differ between codecs')
            print(name, trial['zip_bytes'], 'saved', trial['saved_bytes'], flush=True)
        (root/'pairs.json').write_text(json.dumps(pairs, indent=2)+'\n')


if __name__ == '__main__':
    main()
