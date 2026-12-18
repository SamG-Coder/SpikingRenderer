"""Render the donor controls and all block comparisons using the measured scores."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

INK, MUTED, LINE = '#102c45', '#455f73', '#dae4ea'
TEAL, ORANGE, BLUE = '#006c5f', '#ab4814', '#2d5aa0'


class Chart:
    def __init__(self, width, height, title):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img"><title>{escape(title)}</title>',
            '<rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif">']
        self.text(35, 48, title, 30, INK, 700)

    def text(self, x, y, value, size=17, color=INK, weight=400, anchor='start'):
        self.items.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                          f'text-anchor="{anchor}">{escape(str(value))}</text>')

    def rect(self, x, y, w, h, fill):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')

    def save(self, path):
        path.write_text('\n'.join(self.items+['</g></svg>'])+'\n', encoding='utf8', newline='\n')


def comparison(report, destination):
    extra = 128 if 'blend_14' in report['models'] else 0
    c = Chart(1180, 1003+extra, 'Which donor helps the same 0.5B child?')
    c.text(35, 83, 'Qwen2.5-Instruct   /   172,032 WikiText-2 test decisions   /   640 updates per trained child', 18, MUTED)
    columns = [(495, '14B match', TEAL), (657, '32B match', BLUE),
               (849, 'Accuracy', INK), (1005, 'Perplexity', INK), (1140, 'Finished', MUTED)]
    c.text(35, 131, 'Model or supervision', 16, MUTED, 700)
    for x, header, color in columns:
        c.text(x, 131, header, 16, color, 700, 'end')
    c.rect(35, 146, 1105, 1, LINE)
    models = report['models']
    groups = [
        ('Uncompressed references', [(k, k+'B') for k in ('0.5', '1.5', '14', '32')]),
        ('Generated corrections', [('base', 'Before training'), ('spike_text', 'Text only'),
                              ('spike_0.5', 'Self'), ('spike_1.5', '1.5B donor'),
                              ('spike_14', '14B donor'), ('spike_32', '32B donor')]),
        ('Stored factors · 300 MB', [('direct_14', '14B donor'), ('direct_32', '32B donor')]),
        ('Larger readout · 345 MB', [('wide_14', '14B donor'), ('wide_32', '32B donor')])]
    if extra:
        groups.append(('Equal text and donor loss', [('blend_14', '14B donor'), ('blend_32', '32B donor')]))
    y = 178
    for group, rows in groups:
        c.text(35, y, group, 18, MUTED, 700)
        y += 36
        for name, label in rows:
            m, log = models[name], report['logs'][name]
            if name in ('spike_14', 'spike_32'):
                c.rect(35, y-26, 1105, 37, '#edf6f5')
            c.text(55, y, label, 18, INK, 700 if name in ('spike_14', 'spike_32') else 400)
            fields = [m['agreement'][key]['percent'] for key in ('14', '32')]
            values = [f'{v:.2f}%' for v in [*fields, m['accuracy']]]
            values.extend([f"{m['perplexity']:.2f}", f"{log['completed']} / 24" if 'completed' in log else '—'])
            for i, ((x, _, color), val) in enumerate(zip(columns, values, strict=True)):
                c.text(x, y, val, 18, color, 700 if i < 2 else 400, 'end')
            x = 692
            c.rect(x, y-13, 66, 11, '#e2eaf0')
            c.rect(x, y-13, round(66*m['accuracy']/60, 1), 11, INK)
            y += 37
        c.rect(35, y-18, 1105, 1, LINE)
        y += 18
    c.text(35, 946+extra, 'Match compares the two models’ top choices. Accuracy uses the actual next token. Lower perplexity is better.', 17, MUTED)
    c.text(35, 974+extra, 'Finished counts replies that reached the end marker in 256 tokens. The larger readout uses four times the rank.', 17, MUTED)
    c.save(destination/'comparison.svg')


def color(value):
    low, mid, high = (182, 64, 15), (245, 247, 246), (0, 106, 94)
    a, b = (low, mid) if value <= .5 else (mid, high)
    t = min(1., max(0., (value-(0 if value <= .5 else .5))*2))
    return '#'+''.join(f'{round(x+(y-x)*t):02x}' for x, y in zip(a, b))


def depths(data, destination):
    rows = [('spike_text', 'Text only'), ('spike_14', '14B donor'), ('spike_32', '32B donor'),
            ('wide_14', '14B · 345 MB'), ('wide_32', '32B · 345 MB')]
    if 'blend_14_14' in data:
        rows.extend([('blend_14', '14B + text'), ('blend_32', '32B + text')])
    extra = (len(rows)-5)*183
    c = Chart(1180, 1170+extra, 'What happens inside the 24 child blocks?')
    c.text(35, 82, 'Change in normalized CKA from the untrained base   /   254 validation positions   /   Green indicates greater similarity', 18, MUTED)
    for j, teacher in enumerate(('14', '32')):
        x = 191+486*j
        depth = len(data['base_'+teacher][0])
        c.text(x, 127, f'{teacher}B reference  ·  {depth} blocks', 20, INK, 700)
        for block in (0, depth//4-1, depth//2-1, 3*depth//4-1, depth-1):
            c.text(round(x+448*(block+.5)/depth), 153, block+1, 14, MUTED, anchor='middle')
        for i, (key, title) in enumerate(rows):
            y = 164+i*183
            if not j:
                c.text(35, y+71, title, 17, INK, 700)
                c.text(35, y+94, 'Child block', 15, MUTED)
                for row in (0, 11, 23):
                    c.text(x-12, y+row*7+7, row+1, 14, MUTED, anchor='end')
            for r, values in enumerate(data[key+'_'+teacher]):
                for k, value in enumerate(values):
                    left = round(k*448/depth)
                    delta = value-data['base_'+teacher][r][k]
                    c.rect(x+left, y+r*7, round((k+1)*448/depth)-left, 7, color(.5+delta/.06))
    c.text(35, 1110+extra, 'CKA change', 17, INK, 700)
    for i in range(101):
        c.rect(191+i*4, 1093+extra, 4, 16, color(i/100))
    for tick in (0, .25, .5, .75, 1):
        c.text(193+400*tick, 1130+extra, f'{(tick-.5)*.06:+.3f}' if tick != .5 else '0', 14, MUTED, anchor='middle')
    c.text(650, 1103+extra, 'Each cell compares one child block with one donor block.', 16, MUTED)
    c.text(650, 1127+extra, 'Colors saturate at ±0.03. Similarity is separate from accuracy.', 16, MUTED)
    c.save(destination/'blocks.svg')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scores', type=Path)
    p.add_argument('destination', type=Path)
    args = p.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    comparison(json.loads(args.scores.read_text()), args.destination)
    depths(json.loads(args.scores.with_name('layers.json').read_text()), args.destination)
