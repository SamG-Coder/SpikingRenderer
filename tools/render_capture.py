"""Recover the exact child checkpoints and the spiking readout's channel coordinates."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from bundle import digest
from donor_score import archive
from transfer_report import read


def capture(source, root, cache, exe, donors, methods=('spike', 'wide')):
    root.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    for name in ['base', *(m+'_'+d for d in donors for m in methods)]:
        source_path = source/name
        path, info = archive(source_path)
        if info != read(source_path/'measurement.json')['checkpoint']:
            raise ValueError('Measured archive differs')
        output = cache/(name+'.safetensors')
        if output.exists():
            if digest(output) != info['decoded_sha256']:
                raise ValueError('Existing checkpoint differs')
            if name != 'base':
                continue
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            work = Path(temp).resolve()
            with zipfile.ZipFile(path) as z:
                z.extractall(work)
            cmd = [exe.resolve(), 'recover', '--mode', 'rate', '--dir', '.']
            opts = ['--spike-features', '1'] if name == 'base' else ['--distilled', '1', '--adapter', '1']
            subprocess.run(cmd+opts, check=True, cwd=work)
            checkpoint = work/(info['mode']+'.safetensors')
            if digest(checkpoint) != info['decoded_sha256']:
                raise ValueError('Unexpected native weights')
            if name == 'base':
                if digest(work/'spikes.bin') != digest(source_path/'spikes.bin'):
                    raise ValueError('Channels differ from training')
                shutil.copyfile(work/'channels.fp16', root/'channels.fp16')
                manifest = dict(base=info['decoded_sha256'], spikes=digest(work/'spikes.bin'),
                                positions=digest(work/'channels.fp16'))
                (root/'capture.json').write_text(json.dumps(manifest, indent=2)+'\n', newline='\n')
            if not output.exists():
                checkpoint.replace(output)
        print('Recovered and checked', name, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('out/donors'))
    p.add_argument('--dir', type=Path, default=Path('out/debug'))
    p.add_argument('--cache', type=Path, default=Path('out/debug/cache'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--donors', nargs='+', choices=['14', '32'], default=['32', '14'])
    args = p.parse_args()
    capture(args.source, args.dir, args.cache, args.exe, args.donors)
