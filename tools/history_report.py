"""Pair every prediction by window and export the learned channel map to the CUDA viewer."""
import argparse
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
from safetensors.torch import load_file

from adapter import packet
from bundle import digest
from donor_chart import Chart, INK, LINE, MUTED, ORANGE, TEAL
from donor_score import archive
from history_train import METHODS
from transfer_report import effect, read, test_data

LABELS = dict(plain='Ordinary continuation', history='Error history', xyz='History + base XYZ',
              velocity='Learned XYZ', split='Adaptive splits', shuffled='Shuffled splits')


def population(ref, base, narrow, wide):
    if not ref.shape == base.shape == narrow.shape == wide.shape:
        raise ValueError('Misaligned predictions')
    hard = (base != ref) & (narrow != ref) & (wide != ref)
    safe = (base == ref) & (narrow == ref) & (wide == ref)
    return hard, safe


def changes(ref, prior, current, masks):
    hard, safe = masks
    gains = (current == ref) & (prior != ref)
    lost = (current != ref) & (prior == ref)
    return dict(matches=int((current == ref).sum()), changed=int((prior != current).sum()),
                gains=int(gains.sum()), losses=int(lost.sum()), net=int(gains.sum()-lost.sum()),
                persistent_gains=int((hard & gains).sum()), unanimous_losses=int((safe & lost).sum()))


def read_scores(path, hashes):
    info = read(path/'measurement.json')
    if info['input_sha256'] != hashes or info['picks_sha256'] != digest(path/'test.npy'):
        raise ValueError('Unmatched test predictions at '+str(path))
    return np.load(path/'test.npy'), info


def emit_capture(a, size, records):
    path = a.dir/size/'split'
    viewer = a.viewer/size
    raw = (viewer/'channels.bin').read_bytes()
    header = struct.unpack('<4sIIII', raw[:20])
    if (header != (b'SRD1', 46080, 12, int(size), 1)
            or records['inputs']['children']['spike'] != read(viewer/'donor.json')['checkpoints']['narrow']):
        raise ValueError('Unmatched diagnostic input')
    original = np.frombuffer(raw[20:], '<f4').reshape(-1, 12)
    result = np.load(path/'field.npy')
    if not np.array_equal(result[:, :3], original[:, :3]):
        raise ValueError('Row order changed')
    later = np.load(path/'later.npy')
    transfer = np.load(path.parent/'transfer.npy')
    if not np.array_equal(transfer[:, 0], result[:, 8]):
        raise ValueError('Different split memberships in transfer check')
    data = np.column_stack([result[:, 3:8], later, transfer[:, 1:]]).astype('<f2')
    if not np.isfinite(data).all() or np.any((data[:, 3:] < 0) | (data[:, 3:] > 1)):
        raise ValueError('Invalid field')
    sidecar = viewer/'history.bin'
    with sidecar.open('wb') as f:
        f.write(struct.pack('<4sII', b'SRH1', len(data), int(size))+packet(raw[20:])[4:8])
        data.tofile(f)
    for mode, atlas in [('split', '1'), ('history', '0'), ('transfer','1')]:
        subprocess.run([a.exe, 'render', '--dir', viewer, '--debug', mode, '--atlas', atlas,
                        '--out', a.output/(mode+'_'+size+'.png'), '--zoom', '.88',
                        '--width', '1440', '--height', '900'], check=True)
    return dict(channels_sha256=digest(viewer/'channels.bin'), history_sha256=digest(sidecar))


def collect(a, size, truth, hashes):
    root = a.dir/size
    inputs = read(root/'training_inputs.json')
    source = a.states/size
    meta = read(source/'reference.json')
    if (digest(root/'train.safetensors') != inputs['state_sha256'] or meta['input_sha256'] != hashes
            or meta['targets_sha256'] != inputs['source_sha256'] or digest(source/'test.npy') != meta['picks_sha256']):
        raise ValueError('Unmatched training or test references')
    data = load_file(root/'train.safetensors')
    train_ref = data['ids'][..., 0].numpy()
    train_base, train_prior, train_wide = [data[k].numpy() for k in ('base', 'spike', 'wide')]
    train_masks = population(train_ref, train_base, train_prior, train_wide)
    ref = np.load(source/'test.npy')
    base, _ = read_scores(a.children/'base', hashes)
    prior, baseline = read_scores(a.children/('spike_'+size), hashes)
    wide, wide_info = read_scores(a.children/('wide_'+size), hashes)
    for label, info in [('spike', baseline), ('wide', wide_info)]:
        if info['checkpoint']['decoded_sha256'] != inputs['children'][label]:
            raise ValueError('Different starting children')
    masks = population(ref, base, prior, wide)
    initial = dict(train=int((train_prior == train_ref).sum()), test=int((prior == ref).sum()),
                   correct=int((prior == truth).sum()), nll=baseline['nll'], bytes=baseline['checkpoint']['zip_bytes'])
    report = dict(size=size, inputs=inputs, test_sha256=hashes, donor_sha256=meta['picks_sha256'],
                  positions=truth.size, initial=initial, train_persistent=int(train_masks[0].sum()),
                  train_unanimous=int(train_masks[1].sum()), test_persistent=int(masks[0].sum()),
                  test_unanimous=int(masks[1].sum()), arms={})
    predictions = {'narrow':prior}
    for name in METHODS:
        folder = root/name
        picks, log = read_scores(folder, hashes)
        _, check = archive(folder)
        training = read(folder/'training.json')
        if (check != log['checkpoint'] or log['method'] != name or check['zip_bytes'] != initial['bytes']
                or training['inputs'] != inputs or training['method'] != name
                or digest(folder/'seen.npy') != log['seen_sha256']):
            raise ValueError('Unmatched experiment '+name)
        seen = np.load(folder/'seen.npy')
        row = dict(training=training, measurement=log, train=changes(train_ref, train_prior, seen, train_masks),
                   test=changes(ref, prior, picks, masks), text_effect=effect(picks, prior, truth))
        if (row['test']['matches'] != log['matches'] or row['train']['matches'] != log['seen_matches']
                or int((picks == truth).sum()) != log['correct']):
            raise ValueError('Incorrect recount')
        predictions[name] = picks
        report['arms'][name] = row
    for name in METHODS:
        row = report['arms'][name]
        row['comparisons'] = {k:effect(predictions[name], p, ref) for k,p in predictions.items() if k != name}
        print(size, name, 'train', row['train']['net'], 'test', row['test']['net'],
              'persistent gains', row['test']['persistent_gains'], 'unanimous losses', row['test']['unanimous_losses'])
    transfer = read(root/'transfer.json')
    if (transfer['checkpoint'] != digest(root/'history'/'first'/'adapter.bin')
            or transfer['vectors'] != digest(root/'history'/'first'/'rate-kl.bf16')
            or transfer['validation_sha256'] != meta['val_sha256']):
        raise ValueError('Wrong frozen control')
    report['transfer'] = transfer
    report['capture'] = emit_capture(a, size, report)
    (a.output/(size+'.json')).write_text(json.dumps(report, allow_nan=False, indent=2)+'\n', newline='\n')
    return report


def chart(reports, path):
    c = Chart(1160, 858, 'Do the extra donor matches carry over to test windows?')
    c.text(35, 84, 'Change from the original rank-88 child in percentage points. All archives contain 299,991,128 bytes.', 18, MUTED)
    peak = max(abs(row['test']['net'])*100/report['positions'] for report in reports
               for row in report['arms'].values())
    scale_test = 112/max(.2, peak)
    for j, report in enumerate(reports):
        top = 137+j*338
        c.text(35, top, report['size']+'B donor', 22, INK, 700)
        for x, label in [(317, 'Training'), (584, 'Test'), (949, 'Persistent fixes'), (1125, 'Unanimous losses')]:
            c.text(x, top, label, 16, MUTED, 700, 'start' if x<900 else 'end')
        c.rect(35, top+15, 1090, 1, LINE)
        for i, k in enumerate(METHODS):
            y = top+51+42*i
            row = report['arms'][k]
            if k == 'split':
                c.rect(35, y-25, 1090, 37, '#edf6f5')
            c.text(45, y, LABELS[k], 18, INK, 700 if k == 'split' else 400)
            for section, x, count, scale in [('train', 315, report['inputs']['positions'], 70),
                                              ('test', 680, report['positions'], scale_test)]:
                delta = row[section]['net']*100/count
                width = abs(delta)*scale
                color = TEAL if delta >= 0 else ORANGE
                c.rect(x if delta >= 0 else x-width, y-13, width, 12, color)
                c.rect(x-1, y-18, 2, 22, MUTED)
                c.text(554 if section=='train' else 777, y, f'{delta:+.3f}', 17, color, 700, 'end')
            c.text(949, y, f"{row['test']['persistent_gains']:,}", 18, TEAL, 700, 'end')
            c.text(1125, y, f"{row['test']['unanimous_losses']:,}", 18, ORANGE, 700, 'end')
    c.text(35, 786, 'Training and test bars use separate scales. Training covers 24,576 positions and test covers 172,032.', 17, MUTED)
    c.text(35, 818, 'The last columns count fixes where all three original children missed and losses where all three matched.', 17, MUTED)
    c.save(path)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/history'))
    p.add_argument('--children', type=Path, default=Path('out/donors'))
    p.add_argument('--states', type=Path, default=Path('out/donors'))
    p.add_argument('--source', type=Path, default=Path('out/rate'))
    p.add_argument('--viewer', type=Path, default=Path('docs/results/debug'))
    p.add_argument('--output', type=Path, default=Path('docs/results/history'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    tokens, _, test_hashes = test_data(args.source)
    reports = [collect(args, size, tokens[:,1:].cpu().numpy(), test_hashes) for size in ('14','32')]
    chart(reports, args.output/'comparison.svg')
