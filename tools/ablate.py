"""Break the correspondence of points and chunks while preserving each tensor's point cloud."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from bundle import files, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/dual'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--mode', choices=[f'pair{i}-kl' for i in range(4,9)], default='pair8-kl')
    args = p.parse_args()
    root = args.dir.resolve()
    layout = json.loads((root/'layout.bin').read_bytes()[8:])
    spans = sorted((t['data_offsets'][0]//256,t['data_offsets'][1]//256)
                   for name,t in layout.items() if name!='__metadata__')
    # Use the same permutation in both streams. In the last condition each XYZ
    # still has its real UVW partner, but the pair belongs to a different chunk.
    indices = np.arange(spans[-1][1])
    rng = np.random.default_rng(444)
    for a,b in spans:
        rng.shuffle(indices[a:b])
    with tempfile.TemporaryDirectory(dir=root) as temp:
        work = Path(temp)
        (work/'order').mkdir()
        for name in files(args.mode):
            shutil.copyfile(root/name,work/name)
        paths = ['xyz.fp16','order/xyz.fp16']
        coords = [np.fromfile(root/name,dtype='<u2').reshape(-1,3) for name in paths]
        cases = ['intact','shuffled-xyz','shuffled-uvw','shuffled-both']
        for i,case in enumerate(cases):
            for k,points in enumerate(coords):
                (points[indices] if i & (1<<k) else points).tofile(work/paths[k])
            subprocess.run([args.exe.resolve(),'recover','--dir',work,'--mode',args.mode[:-3],
                            '--distilled','1'],check=True,cwd=work)
            restored = work/(args.mode+'.safetensors')
            if i==0 and digest(restored)!=digest(root/restored.name):
                raise RuntimeError('Intact reconstruction does not match')
            restored.rename(work/(case+'.safetensors'))
        subprocess.run([sys.executable,Path(__file__).with_name('probe.py'),'--dir',work,
                        '--modes',*cases],check=True)
        result = json.loads((work/'held-out.json').read_text())
        original = json.loads((root/'combined.json').read_text())
        if (result['input_sha256']!=original['input_sha256'] or
                result['modes']['intact']['matches_by_window']!=original['modes'][args.mode]['matches_by_window']):
            raise RuntimeError('Inconsistent inputs or intact predictions')
        result.update(source=args.mode, shuffle_seed=444, moved_chunks=int(np.sum(indices!=np.arange(len(indices)))))
        (root/(args.mode+'-ablation.json')).write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
