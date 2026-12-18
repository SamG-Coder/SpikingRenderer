"""Check the reduced-rate intervention and publish row captures and aggregate metrics."""
import argparse
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

from bundle import digest
from donor_chart import Chart, INK, MUTED, LINE, ORANGE, TEAL
from render_capture import capture
from render_probe import identify, load, relative
from transfer_report import effect, read, test_data


def check_training(original, reduced):
    if (original['method'] != 'wide' or reduced['method'] != 'half_lr' or
            original['adapter_lr'] != 2*reduced['adapter_lr']):
        raise ValueError('Expected a halved readout learning rate')
    # Original wide logs predate the blend arm. Apply the same default
    # as donor_report.py for those donor-only training records.
    original = {'text_share': float(original['size'] == 'text'), **original}
    for k in ('base_sha256', 'targets_sha256', 'train_sha256', 'size', 'steps', 'selected', 'reg',
              'selection', 'seed', 'ranks', 'lr', 'top_weight', 'text_share', 'adapter_bytes'):
        if original[k] != reduced[k]:
            raise ValueError('Unmatched training parameter '+k)


def compare(ids, prev, ref, truth):
    return dict(agreement=effect(ids, prev, ref), accuracy=effect(ids, prev, truth),
                changed=int((ids != prev).sum()), fixed=int(((ids == ref) & (prev != ref)).sum()),
                lost=int(((ids != ref) & (prev == ref)).sum()))


def measure_control(a, size, folder, baseline, truth, hashes):
    root = a.children
    path = root/('half_lr_'+size)
    wide = root/('wide_'+size)
    training, original = read(path/'training.json'), read(wide/'training.json')
    check_training(original, training)
    info = read(path/'measurement.json')
    if (info['input_sha256'] != hashes or info['val_sha256'] != baseline['validation_sha256']
            or info['checkpoint']['zip_bytes'] != read(wide/'measurement.json')['checkpoint']['zip_bytes']
            or digest(path/'test.npy') != info['picks_sha256']
            or digest(a.states/size/'test.npy') != baseline['donor_picks_sha256']):
        raise ValueError('Unmatched control or test data')
    ids = np.load(path/'test.npy')
    ref = np.load(a.states/size/'test.npy')
    if ids.shape != truth.shape or ids.shape != ref.shape:
        raise ValueError('Different test shapes')
    stats = dict(positions=ids.size, matches=int((ids == ref).sum()), correct=int((ids == truth).sum()),
                 history=training, measurement=info, original_history=original)
    for target in ('donor', 'text'):
        src = a.dir/target/size
        report = read(src/'scores.json')
        if report['test_sha256'] != hashes or report['donor'] != size or report['target'] != target:
            raise ValueError('Inconsistent frame metadata')
        frames = np.load(src/'frames.npz')
        if not np.array_equal(frames['truth'], truth):
            raise ValueError('Wrong test tokens')
        for k, r in report['test'].items():
            if (int((frames[k] == ref).sum()) != r['matches'] or int((frames[k] == truth).sum()) != r['correct']):
                raise ValueError('Frame failed verification '+k)
        stats[target+'_spatial_vs_shuffled'] = compare(frames['spatial'], frames['shuffled'], ref, truth)
        if target == 'donor':
            for label in ('narrow', 'wide'):
                stats['vs_'+label] = compare(ids, frames[label], ref, truth)
            both = (frames['narrow'] == ref) | (frames['wide'] == ref)
            stats['either_endpoint_correct'] = int(both.sum())
            stats['neither_endpoint_correct'] = int((~both).sum())
        (folder/(target+'.json')).write_bytes((src/'scores.json').read_bytes())
    return stats


def channels(a, size, folder, report, stats):
    path = a.dir/'donor'/size/'channels.bin'
    if digest(path) != report['fields']['channel_sha256']:
        raise ValueError('Unverified capture')
    with path.open('rb') as f:
        magic, count, width, donor, target = struct.unpack('<4sIIII', f.read(20))
        if (magic, count, width, donor, target) != (b'SRD1', 205824, 11, int(size), 1):
            raise ValueError('Invalid capture')
        records = np.fromfile(f, '<f4').reshape(count, width)
    positions = np.fromfile(a.dir/'channels.fp16', '<f2').reshape(-1, 3)
    if not np.array_equal(records[:, :3], positions):
        raise ValueError('Freshly decoded positions differ from probe')
    stats['capture'] = read(a.dir/'capture.json')
    base = load(a.children, a.cache, 'base')
    reduced = load(a.children, a.cache, 'half_lr_'+size)
    layout = json.loads((a.children/'base'/'layout.bin').read_bytes()[8:])
    names = sorted((layout[k]['data_offsets'][0], k) for k in base if identify(k)[0] >= 0)
    start = 0
    parts = []
    for _, k in names:
        n, m = base[k].shape
        layer, kind = identify(k)
        part = records[start:start+n+m]
        if not (np.all(part[:n, 3:6] == [layer, kind, 0]) and np.all(part[n:, 3:6] == [layer, kind, 1])):
            raise ValueError('Position mismatch for '+k)
        parts.append(relative(base[k], reduced[k]).cpu().numpy())
        start += n+m
    field = np.column_stack([records, np.concatenate(parts)]).astype('<f4')
    if not np.isfinite(field).all():
        raise ValueError('Nonfinite step diagnostic')
    rows = field[field[:, 5] == 0]
    stats['median_relative_l2'] = dict(zip(['narrow', 'wide', 'half_lr'],
                                          np.median(rows[:, [6, 7, 11]], axis=0).tolist()))
    for dest, pts in [(a.dir/'control'/size, field), (folder, rows)]:
        dest.mkdir(parents=True, exist_ok=True)
        with (dest/'channels.bin').open('wb') as f:
            f.write(struct.pack('<4sIIII', magic, len(pts), pts.shape[1], donor, target))
            pts.tofile(f)
    stats['row_capture_sha256'] = digest(folder/'channels.bin')


def chart(reports, path):
    c = Chart(1080, 577, 'Where a wider correction changes the answer')
    c.text(35, 83, 'Matches with the donor gained and lost across 172,032 test positions, grouped by the narrow child’s logit gap.', 17, MUTED)
    for i, (size, report) in enumerate(reports.items()):
        x = 35+525*i
        c.text(x, 137, size+'B donor', 23, INK, 700)
        c.text(x, 178, 'Gap', 16, MUTED, 700)
        for offset, label, color in [(182, 'Lost', ORANGE), (245, 'Gained', TEAL), (478, 'Net', INK)]:
            c.text(x+offset, 178, label, 16, color, 700, 'start' if label == 'Gained' else 'end')
        c.rect(x, 190, 480, 1, LINE)
        bins = report['margin_bins']
        for j, b in enumerate(bins+[report['test']['wide']]):
            y = 224+52*j
            gap = ['< 0.25','0.25–0.5','0.5–1','1–2','2+','All'][j]
            left, right = b['donor_broken'], b['donor_fixed']
            c.text(x, y, gap, 17, INK, 700 if j == 5 else 400)
            c.text(x+478, y, f'{right-left:+,}', 18, TEAL if right > left else ORANGE, 700, 'end')
            a, d = left/32, right/32
            c.rect(x+217-a, y-13, a, 12, ORANGE)
            c.rect(x+219, y-13, d, 12, TEAL)
            c.text(x+209-a, y, f'{left:,}', 16, INK, 400, 'end')
            c.text(x+227+d, y, f'{right:,}', 16)
        c.rect(x+217, 191, 2, 315, LINE)
        c.rect(x, 448, 480, 1, LINE)
    c.text(35, 548, 'The gap is the difference between the two highest logits. A smaller gap means a closer decision.', 17, MUTED)
    c.save(path)


def run(a):
    capture(a.children, a.dir, a.cache, a.exe, ['14','32'], methods=('half_lr',))
    test, _, hashes = test_data(a.source)
    truth = test[:, 1:].cpu().numpy()
    reports = {}
    for size in ('14','32'):
        folder = a.output/size
        folder.mkdir(parents=True, exist_ok=True)
        report = reports[size] = read(a.dir/'donor'/size/'scores.json')
        stats = measure_control(a, size, folder, report, truth, hashes)
        channels(a, size, folder, report, stats)
        (folder/'control.json').write_text(json.dumps(stats, allow_nan=False, indent=2)+'\n', newline='\n')
        print(size, stats['matches'], stats['correct'], stats['median_relative_l2'], flush=True)
        for mode, atlas in [('movement', 0), ('impact', 1), ('conflict', 1), ('step', 0)]:
            subprocess.run([a.exe, 'render', '--dir', folder, '--debug', mode, '--atlas', str(atlas),
                            '--width', '1600', '--height', '990', '--zoom', '.9'], check=True)
    chart(reports, a.output/'margins.svg')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('out/debug/cache'))
    p.add_argument('--dir', type=Path, default=Path('out/debug'))
    p.add_argument('--children', type=Path, default=Path('out/donors'))
    p.add_argument('--states', type=Path, default=Path('out/donors'))
    p.add_argument('--source', type=Path, default=Path('out/rate'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--output', type=Path, default=Path('docs/results/debug'))
    run(p.parse_args())
