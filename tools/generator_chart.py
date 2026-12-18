"""Render paired storage and agreement measurements as a portable SVG."""
import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape


def render(data):
    models = data['models']
    rows = []
    for name, cfg in data['training'].items():
        if not cfg['generated']:
            continue
        direct = name.replace('spike_', 'direct_', 1)
        if direct not in models:
            continue
        base = 'baseline' if cfg['base'] == 'tiny' else 'base_'+cfg['base']
        for control in (direct, direct+'_last'):
            key = name+'_vs_'+control
            if key not in data['contrasts']:
                continue
            ref = data['contrasts'][key]['agreement']
            rows.append((cfg['steps'], cfg['adapter_bytes']/1e6, models[base]['large']['percent'],
                         models[name]['large']['percent'], models[control]['large']['percent'],
                         ref['percentage_points'], *ref['paired_95_percentile_interval_pp'], control != direct))
    rows.sort(key=lambda row: (row[0], row[1], row[-1]))
    n = len(rows)
    height = 262+70*n
    ink, muted = '#102941', '#506477'
    teal, orange, gray = '#007562', '#bd4e1d', '#70879e'
    tags = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1230" height="{height}" viewBox="0 0 1230 {height}" role="img">',
            '<title>Agreement with original Qwen2.5-1.5B-Instruct by correction budget</title>',
            f'<rect width="1230" height="{height}" fill="#ffffff"/>',
            '<g font-family="Arial, sans-serif">']

    def text(x, y, label, size=16, fill=ink, weight=400, anchor='start'):
        tags.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
                    f'font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        tags.append(f'<path d="M{x1:.2f} {y1} L{x2:.2f} {y2}" stroke="{color}" stroke-width="{width}"/>')

    def dot(x, y, color):
        tags.append(f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="{color}"/>')

    text(36, 46, 'How much agreement does each correction budget buy?', 28, ink, 700)
    text(36, 77, 'Qwen2.5-1.5B-Instruct reference    /    172,032 next-token choices    /    Complete student ZIP under 300 MB', 17, muted)
    for x, color, label in [(38, gray, 'Untuned base'), (210, orange, 'Stored factors'), (391, teal, 'Generated from spikes')]:
        dot(x+4, 114, color)
        text(x+20, 120, label, 16, color, 700)
    text(660, 120, 'Bars show paired 95% intervals for the difference', 16, muted)
    text(36, 168, 'Corrections', 16, ink, 700)
    text(143, 168, 'Step cap', 16, ink, 700)
    text(226, 168, 'Parent agreement', 16, ink, 700)
    text(647, 168, 'Stored', 16, orange, 700, 'middle')
    text(745, 168, 'Generated', 16, teal, 700, 'middle')
    text(830, 168, 'Generated minus stored (points)', 16, ink, 700)
    lo = math.floor(min(min(r[2:5]) for r in rows))
    hi = math.ceil(max(max(r[2:5]) for r in rows))
    span = max(.1, math.ceil(10*max(max(abs(r[6]),abs(r[7])) for r in rows))/10)
    bottom = 182+n*70

    def x(v):
        return 230+350*(v-lo)/(hi-lo)

    def dx(v):
        return 955+126*v/span

    for i in range(lo, hi+1):
        line(x(i), 182, x(i), bottom, '#e0e8ec')
        text(round(x(i)), bottom+23, f'{i}%', 14, muted, anchor='middle')
    for i in [-span, 0, span]:
        line(dx(i), 182, dx(i), bottom, '#869cae' if i==0 else '#e0e8ec')
        text(round(dx(i)), bottom+23, f'{i:+.1f}' if i else '0', 14, muted, anchor='middle')
    for j, (steps, mb, base, spike, stored, delta, low, high, last) in enumerate(rows):
        y = 217+j*70
        line(35, y-35, 1194, y-35, '#dbe4ec', 2 if j and rows[j-1][0]!=steps else 1)
        text(36, y+6, f'{mb:.2f} MB', 17, ink, 700)
        text(153, y+6, str(steps)+('*' if last else ''), 17, muted)
        line(x(base), y, x(stored), y-8, '#bccad4', 2)
        line(x(base), y, x(spike), y+8, '#bccad4', 2)
        dot(x(base), y, gray)
        dot(x(stored), y-8, orange)
        dot(x(spike), y+8, teal)
        text(647, y+6, f'{stored:.2f}%', 17, orange, 700, 'middle')
        text(745, y+6, f'{spike:.2f}%', 17, teal, 700, 'middle')
        color = teal if delta>=0 else orange
        line(dx(low), y, dx(high), y, color, 3)
        for v in [low, high]:
            line(dx(v), y-6, dx(v), y+6, color, 2)
        dot(dx(delta), y, color)
        text(1190, y+6, f'{delta:+.3f}', 16, color, 700, 'end')
    line(35, bottom, 1194, bottom, '#dbe4ec')
    note = 'The 98% target is outside the zoomed range. Validation selected the checkpoints.'
    if any(row[-1] for row in rows):
        note += '   * Both models use the final step in this extra comparison.'
    text(36, bottom+58, note, 15, muted)
    return '\n'.join(tags+['</g>', '</svg>', ''])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(render(json.loads(args.input.read_text())), encoding='utf-8')
