"""Convert raw, unscaled 3D positions to a colored binary PLY for inspection."""
import json
from pathlib import Path
import argparse

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--dir', type=Path, default=Path('out/learned'))
root = parser.parse_args().dir
raw = (root / 'layout.bin').read_bytes()
assert len(raw) == 8 + int.from_bytes(raw[:8], 'little')
tensors = json.loads(raw[8:])
xyz = np.fromfile(root/'xyz.fp16', dtype='<f2').reshape(-1,3).astype('<f4')
assert np.isfinite(xyz).all()
points = np.empty(len(xyz), dtype=[('xyz','<f4',3), ('rgb','u1',3)])
points['xyz'] = xyz
stats = {'count':len(xyz),'covariance_eigenvalues':np.linalg.eigvalsh(np.cov(xyz.T)).tolist(),
         'groups':{}}
tags = np.full(len(xyz),-1,dtype='i1')
palette = [('up_down',[39,117,255]), ('embedding',[255,142,40]), ('gate',[33,243,218]),
           ('attention',[247,71,232]), ('vector',[255,255,255])]
for key, t in tensors.items():
    if key == '__metadata__':
        continue
    start, end = t['data_offsets']
    i = (4 if len(t['shape'])==1 else 1 if 'embed_tokens' in key else
         2 if 'gate_proj' in key else 3 if 'self_attn' in key else 0)
    tags[start//256:end//256] = i
assert np.all(tags >= 0)
for i,(name,rgb) in enumerate(palette):
    a = xyz[tags==i].astype('f8')
    if not len(a):
        continue
    stats['groups'][name]={'count':len(a), 'centroid':a.mean(axis=0).tolist(),
                           'median_radius':float(np.median(np.linalg.norm(a,axis=1)))}
    points['rgb'][tags==i] = rgb
(root/'cloud.json').write_text(json.dumps(stats,indent=2)+'\n')
with (root/'cloud.ply').open('wb') as out:
    out.write(f"""ply
format binary_little_endian 1.0
comment Raw spiking autoencoder XYZ, color by tensor type only
element vertex {len(xyz)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
""".encode('ascii'))
    points.tofile(out)
with (root/'cloud.ply').open('rb') as f:
    while f.readline()!=b'end_header\n':
        pass
    loaded = np.fromfile(f,dtype=points.dtype)
    assert np.array_equal(loaded['xyz'],xyz)
print(json.dumps(stats,indent=2))
