"""Render the first changed decision in each trace and optionally all 128 measured frames."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from bundle import digest
from transfer_report import read


def render(args, size):
    root = args.dir/size
    path = root/'context.bin'
    if read(root/'results.json')['trace']['sha256'] != digest(path):
        raise ValueError('Trace changed')
    events = np.fromfile(path, '<u4', count=128*3, offset=16).reshape(-1, 3)[:, 2]
    first = int((events != 0).argmax())
    command = [args.exe, 'render', '--dir', root, '--debug', 'context', '--width', '1440',
               '--height', '900', '--zoom', '1.05']
    subprocess.run([*command, '--time', str(first/127), '--out', root/'context.png'], check=True)
    if args.video:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            subprocess.run([*command, '--frames', '128', '--out', work/'token.png'], check=True)
            subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-framerate', '7',
                            '-i', work/'token_%04d.png', '-vf', 'fps=28,format=yuv420p',
                            '-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-movflags',
                            '+faststart', root/'context.mp4'], check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('docs/results/dynamic'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--video', action='store_true')
    args = p.parse_args()
    for donor in ('14', '32'):
        render(args, donor)
