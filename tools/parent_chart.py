"""Render a direct-parent comparison as a stand-alone SVG."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape


def chart(data):
    navy, gray, line = '#102c45', '#496477', '#dce6eb'
    spike, direct, tuned, pure = '#007663', '#b54817', '#305caa', '#65778a'
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="795" viewBox="0 0 1160 795" role="img">',
           '<title>Compressed Qwen2.5-1.5B-Instruct compared with its original predictions</title>',
           '<rect width="1160" height="795" fill="white"/>', '<g font-family="Arial,sans-serif">']

    def text(x, y, s, size=16, color=navy, weight=400, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')

    def stroke(points, color=line, width=1):
        path = ' '.join(f'{x:.2f},{y:.2f}' for x, y in points)
        out.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    def key(x, y, s, color):
        stroke([(x, y-6), (x+18, y-6)], color, 4)
        text(x+25, y, s, 15, color, 700)

    text(36, 47, 'How much of the 1.5B parent survives in 300 MB?', 29, navy, 700)
    text(36, 80, 'Qwen2.5-1.5B-Instruct  /  172,032 WikiText-2 test choices  /  Each ZIP includes all weight data', 17, gray)
    text(36, 127, 'Direct compression method', 16, navy, 700)
    text(327, 127, 'Parent agreement', 16, navy, 700)
    text(901, 127, 'Match', 16, navy, 700, 'end')
    text(1000, 127, 'Accuracy', 16, navy, 700, 'end')
    text(1124, 127, 'ZIP (MB)', 16, navy, 700, 'end')
    stroke([(36, 143), (1124, 143)])
    for tick in (0, 25, 50, 75, 98):
        x = 327+4.9*tick
        color = gray if tick == 98 else line
        stroke([(x, 147), (x, 371)], color)
        text(round(x), 393, ('Goal ' if tick == 98 else '')+str(tick)+'%', 14, gray, anchor='middle')
    for j, (k, label, color) in enumerate([
            ('base', 'Untuned base for corrections', pure), ('pure', 'Full-budget quantization', pure),
            ('vectors', 'Quantization + tuned vectors', tuned),
            ('direct', 'Stored corrections', direct), ('spike', 'Spike-generated corrections', spike)]):
        y = 169+j*45
        model = data['models'][k]
        value = model['large']['percent']
        text(36, y+6, label, 17, color, 700)
        stroke([(327, y), (327+value*4.9, y)], color, 16)
        text(901, y+6, f'{value:.2f}%', 17, color, 700, 'end')
        text(1000, y+6, f"{model['accuracy_percent']:.2f}%", 17, navy, 400, 'end')
        text(1124, y+6, f"{model['checkpoint']['zip_bytes']/1e6:.6f}", 16, navy, 400, 'end')
    stroke([(36, 423), (1124, 423)])
    text(36, 464, 'Agreement during training', 21, navy, 700)
    text(621, 464, 'Hidden state similarity to the parent', 21, navy, 700)
    text(36, 492, 'Top choices on 8,192 validation positions', 15, gray)
    text(621, 492, 'Mean cosine similarity on 2,048 validation positions', 15, gray)
    key(36, 528, 'Spiking', spike)
    key(153, 528, 'Stored', direct)
    key(263, 528, 'Tuned vectors', tuned)
    key(621, 528, 'Spiking', spike)
    key(725, 528, 'Embedding only', tuned)
    key(892, 528, 'Blocks only', direct)
    key(1030, 528, 'Pure', pure)
    for x, labels in [(80, ['0%', '15%', '30%', '45%', '60%']), (666, ['-0.25', '0', '0.25', '0.5', '0.75', '1'])]:
        for j, s in enumerate(labels):
            y = round(713-156*j/(len(labels)-1))
            stroke([(x, y), (x+440, y)], gray if s == '0' else line)
            text(x-10, y+5, s, 14, gray, anchor='end')
    steps = max(v['steps'] for v in data['training'].values())
    for j in range(5):
        text(80+110*j, 738, str(steps*j//4), 14, gray, anchor='middle')
        text(666+110*j, 738, str(j*7), 14, gray, anchor='middle')
    text(300, 770, 'Optimizer step', 15, gray, anchor='middle')
    text(886, 770, 'Layer (0 is the input embedding)', 15, gray, anchor='middle')
    for k, color in [('vectors', tuned), ('direct', direct), ('spike', spike)]:
        t = data['training'][k]
        stroke([(80+440*r['step']/steps, 713-260*r['validation_matches']/t['validation_positions'])
                for r in t['history']], color, 3 if k == 'spike' else 4)
    for k, color in [('only_embedding', tuned), ('only_blocks', direct), ('pure', pure), ('spike', spike)]:
        values = data['diagnostic'][k]['mean_hidden_cosine']
        stroke([(666+440*j/28, 713-156*(v+.25)/1.25) for j, v in enumerate(values)], color, 3)
    return '\n'.join(out+['</g>', '</svg>', ''])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    a.output.write_text(chart(json.loads(a.input.read_text())), encoding='utf8', newline='\n')
