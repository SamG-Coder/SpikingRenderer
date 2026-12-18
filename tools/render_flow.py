"""Build Lagrangian channel tracks and compare local velocity with shuffled neighborhoods."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import zipfile

import numpy as np

from adapter import packet
from bundle import digest
from transfer_report import read


def cancellation(velocity, cell):
    lengths = np.bincount(cell, weights=np.linalg.norm(velocity, axis=1))
    totals = np.stack([np.bincount(cell, weights=v) for v in velocity.T], axis=1)
    net = np.linalg.norm(totals, axis=1)
    ratio = np.divide(net, lengths, out=np.ones_like(net), where=lengths > 0)
    # Zero motion cancels nothing. Weight aggregate by travel, not occupancy.
    overall = 1-net.sum()/lengths.sum() if lengths.sum() else 0.
    return (1-ratio[cell]).clip(0, 1), float(overall)


def analyze(xyz, rows):
    # Initial neighborhoods are fixed in the re-encoded narrow child.
    # The unmodified routing positions stay separate in channels.bin.
    cell = np.zeros(len(rows), dtype='i')
    for axis in xyz[0].T:
        cell = 8*cell+np.searchsorted(np.quantile(axis, np.arange(1, 8)/8), axis)
    velocity = np.diff(xyz, axis=0)
    distance = np.linalg.norm(velocity, axis=2)
    p95 = float(np.percentile(distance, 95))
    travel = distance.sum(0)
    direct = np.linalg.norm(xyz[-1]-xyz[0], axis=1)
    if p95 <= 0 or not np.isfinite(xyz).all():
        raise ValueError('Invalid or stationary capture')
    layers = rows[:, 3]*3+rows[:, 4]
    groups = [np.flatnonzero(layers == k) for k in np.unique(layers)]
    rng = np.random.default_rng(104)
    permutations = []
    for _ in range(20):
        idx = np.arange(len(rows))
        for g in groups:
            idx[g] = rng.permutation(g)
        permutations.append(idx)
    parts, diagnostics = [], []
    for i, v in enumerate(velocity):
        local, total = cancellation(v, cell)
        null = [cancellation(v[p], cell)[1] for p in permutations]
        diagnostics.append(dict(start=i/8, end=(i+1)/8, cancellation=total,
                                shuffled_mean=float(np.mean(null)), shuffled_min=min(null),
                                shuffled_max=max(null), median_movement=float(np.median(distance[i]))))
        parts.append(np.column_stack([distance[i]/p95, local]))
    values = np.concatenate([xyz, np.stack([parts[0], *parts])], axis=-1).astype('<f2')
    stats = dict(moving_rows=int((travel>0).sum()), cells=int(len(np.unique(cell))),
                 median_straightness=float(np.median(direct[travel>0]/travel[travel>0])),
                 displacement_p95=p95, intervals=diagnostics)
    return values, stats


def run(a, size):
    raw, dest = a.dir/'donor'/size, a.output/size
    path = raw/'trace.fp16'
    report = read(raw/'trajectory.json')
    control = read(dest/'control.json')
    checks = read(dest/'donor.json')
    if (digest(dest/'channels.bin') != control['row_capture_sha256'] or report['donor'] != size
            or checks['checkpoints'] != report['checkpoints'] or checks['test_sha256'] != report['test_sha256']
            or checks['donor_picks_sha256'] != report['reference_sha256']):
        raise ValueError('Trajectory has different inputs')
    network, seed = a.children/'base/network.bin', a.children/'base/seed.txt'
    with zipfile.ZipFile(a.children/'base/rate.zip') as z:
        for f in (network, seed):
            if f.read_bytes() != z.read(f.name):
                raise ValueError('Different base network or seed')
    first, last = [a.cache/(k+'_'+size+'.safetensors') for k in ('spike', 'wide')]
    if digest(first) != checks['checkpoints']['narrow'] or digest(last) != checks['checkpoints']['wide']:
        raise ValueError('Decoded checkpoint differs')
    subprocess.run([a.exe, 'trace', '--dir', raw, '--network', network, '--seed', seed.read_text().strip(),
                    '--model', first, '--targets', last], check=True)
    data = np.fromfile(raw/'channels.bin', '<f4', offset=20).reshape(-1, 11)
    blob = (dest/'channels.bin').read_bytes()[20:]
    rows = np.frombuffer(blob, '<f4').reshape(-1, 12)
    active = data[:, 5] == 0
    if digest(raw/'channels.bin') != checks['fields']['channel_sha256'] or not np.array_equal(rows[:, :11], data[active]):
        raise ValueError('Row mapping differs')
    xyz = np.fromfile(path, '<f2').reshape(9, len(data), 3)[:, active].astype('d')
    fields, report['motion'] = analyze(xyz, rows)
    with (dest/'flow.bin').open('wb') as f:
        f.write(struct.pack('<4sII', b'SRF1', len(rows), int(size))+packet(blob)[4:8])
        for b in report['frames']:
            f.write(struct.pack('<III', b['matches'], b.get('gained', 0), b.get('lost', 0)))
        fields.tofile(f)
    report.update(flow_sha256=digest(dest/'flow.bin'), channels_sha256=digest(dest/'channels.bin'),
                  trace_sha256=digest(path), network_sha256=digest(network))
    (dest/'flow.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n', newline='\n')
    subprocess.run([a.exe, 'render', '--dir', dest, '--debug', 'flow', '--time', '.375',
                    '--width', '1600', '--height', '990', '--zoom', '.9'], check=True)
    if a.video:
        with tempfile.TemporaryDirectory(dir=a.dir) as temp:
            frames = Path(temp)
            subprocess.run([a.exe, 'render', '--dir', dest, '--debug', 'flow', '--frames', '241',
                            '--out', frames/'frame.png', '--width', '1280', '--height', '800',
                            '--zoom', '.87'], check=True)
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '24', '-i', frames/'frame_%04d.png',
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-movflags', '+faststart',
                            dest/'flow.mp4'], check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('out/debug/cache'))
    p.add_argument('--dir', type=Path, default=Path('out/debug'))
    p.add_argument('--children', type=Path, default=Path('out/donors'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--output', type=Path, default=Path('docs/results/debug'))
    p.add_argument('--video', action='store_true', help='Also encode an H.264 preview with FFmpeg')
    args = p.parse_args()
    for size in ('32','14'):
        run(args, size)
