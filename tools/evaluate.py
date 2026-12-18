"""Independent weight audit and short teacher-forced Qwen behavior test.

Use the pinned tokenizer/config from fetch-qwen.ps1. No remote model code.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import Qwen2Config, Qwen2ForCausalLM

# Fixed ordinary strings, unrelated to autoencoder training. Score every token
# after the first, restarting the context for each entry.
TEXTS = [
    "The capital of France is Paris. The river Seine runs through the city and flows into the English Channel.",
    "A triangle has three sides. A square has four sides of equal length and four right angles.",
    "The fastest way to get from the station to the library is to follow the road past the park.",
    "When water freezes, its molecules form a crystalline structure and the volume of the water increases.",
    "At sunset we walked back to the house, hung our coats by the door and put the kettle on.",
    "The first five prime numbers are 2, 3, 5, 7 and 11. The next prime number is 13.",
    "In the middle of the night, a sudden burst of rain woke the cat sleeping on the windowsill.",
    "To make a cup of coffee, grind the beans, add hot water and let it brew for a few minutes.",
    "The train was due at half past nine, but a broken signal delayed its arrival by twenty minutes.",
    "If you double the length and width of a rectangle, its area becomes four times as large.",
    "Earth completes one orbit around the Sun in approximately 365 days. The Moon orbits Earth.",
    "The music was so quiet that the audience could hear the sound of the pianist turning the pages.",
    "To calculate the average of a list of numbers, add them together and divide the sum by the count.",
    "A computer can store a binary digit as either a zero or a one. Eight bits make up a byte.",
    "The first step in fixing a bug is to reproduce it with a small test case that fails consistently.",
    "In Python, a dictionary maps keys to values. An empty dictionary can be written as {}.",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
    "for (int i = 0; i < 10; ++i) {\n    std::cout << i << std::endl;\n}\n",
    "SELECT customer_id, COUNT(*) AS orders FROM purchases GROUP BY customer_id ORDER BY orders DESC;",
    "The derivative of x squared with respect to x is two times x. The derivative of a constant is zero.",
    "One, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve.",
    "A camera lens focuses light onto a sensor. The aperture controls how much light reaches that sensor.",
    "A neural network updates its parameters by computing the gradient of the loss with respect to each parameter.",
    "Once upon a time there was a small village near a forest, and at the edge of the forest stood an old mill.",
    "After the storm passed, the clouds parted and a rainbow appeared above the mountains in the distance.",
    "When the program finishes, it writes the result to a file and closes the connection to the server.",
    "The book was translated into several languages and sold more than a million copies around the world.",
    "In a game of chess, each player starts with sixteen pieces, including one king and one queen.",
    "The bakery opens at seven in the morning and sells bread, cakes and freshly baked pastries.",
    "The opposite of hot is cold, and the opposite of left is right. The sun rises in the east.",
    "A new battery should be stored in a cool, dry place away from direct sunlight and excessive heat.",
    "We will meet at the entrance to the museum at noon, then walk to the restaurant for lunch.",
]

# Kept separate from the 32 texts used when deciding to protect 1D vectors.
CHECK = [
    "The ticket was valid for a single trip. To return home, the passenger had to purchase another one.",
    "Q: How many minutes are there in two hours?\nA: There are 120 minutes in two hours.",
    "During a lunar eclipse the Earth passes between the Sun and the Moon, casting a shadow on the Moon.",
    "The company plans to publish its annual report by the end of March, according to a statement on Tuesday.",
    "def dot(a, b):\n    assert len(a) == len(b)\n    return sum(x * y for x, y in zip(a, b))",
    "Some birds migrate thousands of kilometres each year in search of food and suitable places to breed.",
    "Un chat gris était assis devant la fenêtre. Il regardait les oiseaux qui volaient dans le jardin.",
    "天空中飘着几朵白云，微风吹过湖面，远处的山峰倒映在清澈的水中。",
    "The recipe calls for three eggs and two cups of flour. To make half as much, divide each quantity by two.",
    "When the last guest had gone, she turned off the kitchen light and quietly closed the door behind her.",
    "A decimal number can be converted to binary by repeatedly dividing by two and recording the remainders.",
    "The HTTP response status code 404 indicates that the requested resource could not be found on the server.",
    "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday. There are seven days in a week.",
    "El agua del río fluye desde las montañas hasta el mar, atravesando un valle de campos verdes.",
    "A little after midnight the thermometer showed a temperature of three degrees below zero.",
    "The following shell command prints the names of all files in the current directory, including hidden files.",
]

def metrics(s):
    n, equal, sign, xx, yy, xy, error, absolute = s
    return dict(values=int(n), exact=int(equal), exact_fraction=equal/n,
                sign_fraction=sign/n, cosine=xy/math.sqrt(max(xx*yy, 1e-100)),
                relative_l2=math.sqrt(error/max(xx, 1e-100)), rmse=math.sqrt(error/n),
                mae=absolute/n)

def weight_report(original, recovered, output):
    assert original.keys() == recovered.keys()
    totals = {k: np.zeros(8) for k in ('all', 'matrix', 'norm', 'bias')}
    rows = []
    for key, x in original.items():
        y = recovered[key]
        assert x.shape == y.shape and x.dtype == y.dtype == torch.bfloat16
        sums = np.zeros(8)
        for a, b in zip(x.flatten().split(2**22), y.flatten().split(2**22)):
            aa, bb = a.float(), b.float()
            d = aa - bb
            counts = [(a.view(torch.int16)==b.view(torch.int16)).sum(),
                      (aa.signbit()==bb.signbit()).sum()]
            numbers = [torch.sum(t, dtype=torch.float64) for t in
                       (aa*aa, bb*bb, aa*bb, d*d, d.abs())]
            sums += np.array([a.numel(), *torch.stack(counts + numbers).cpu().tolist()])
        kind = 'matrix' if x.ndim > 1 else ('norm' if 'norm' in key else 'bias')
        totals[kind] += sums
        totals['all'] += sums
        rows.append(dict(tensor=key, **metrics(sums)))
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return {k: metrics(v) for k, v in totals.items()}

@torch.inference_mode()
def behavior(model, tensors, tokenizer):
    missing, extra = model.load_state_dict(tensors, strict=False)
    assert missing == ['lm_head.weight'] and not extra
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    ids = [torch.tensor(tokenizer.encode(t).ids,device='cuda') for t in TEXTS+CHECK]
    # Right padding comes after all scored positions under causal attention.
    outputs, targets = [], []
    for i in range(0,len(ids),8):
        seq=ids[i:i+8]
        tokens=torch.nn.utils.rnn.pad_sequence(seq,batch_first=True)
        logits=model(tokens,use_cache=False).logits
        for scores, tokens in zip(logits, seq):
            outputs.append(scores[:len(tokens)-1].float())
            targets.append(tokens[1:])
    logits=torch.cat(outputs)
    targets=torch.cat(targets)
    assert logits.isfinite().all()
    return logits, targets

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=Path, default=Path('out/learned'))
    parser.add_argument('--modes', nargs='+')
    parser.add_argument('--report', default='recovery.json')
    args = parser.parse_args()
    if args.modes is None:
        args.modes=['xyz','rank','ordered','refined','protected','exact']
        if (args.dir/'control.safetensors').is_file():
            args.modes.append('control')
    root = Path('models')
    original = load_file(root/'qwen2.5-0.5b-instruct.safetensors',device='cuda')
    tokenizer = Tokenizer.from_file(str(root/'tokenizer.json'))
    config = Qwen2Config.from_json_file(str(root/'config.json'))
    config._attn_implementation = 'sdpa'
    model = Qwen2ForCausalLM(config).to(device='cuda',dtype=torch.float32).eval()
    split = sum(len(tokenizer.encode(t).ids)-1 for t in TEXTS)
    results = {'probe_sha256':hashlib.sha256('\n'.join(TEXTS+CHECK).encode()).hexdigest()}
    for mode in ['original',*args.modes]:
        item = {}
        if mode=='original':
            weights = original
        else:
            weights = load_file(args.dir/(mode+'.safetensors'),device='cuda')
            item['weights']=weight_report(original,weights,args.dir/(mode+'.csv'))
            print(mode, json.dumps(item['weights']),flush=True)
        logits, labels = behavior(model,weights,tokenizer)
        if mode=='original':
            ref = logits.argmax(-1)
            reference = logits.log_softmax(-1)
        top = logits.argmax(-1)
        pred = logits.log_softmax(-1)
        for name,idx in [('development',slice(0,split)),('check',slice(split,None)),
                         ('behavior',slice(None))]:
            n = len(labels[idx])
            item[name]=dict(tokens=n,
                            correct=int((top[idx]==labels[idx]).sum()),
                            agreement=int((top[idx]==ref[idx]).sum()),
                            mean_kl=float((reference[idx].exp()*(reference[idx]-pred[idx])).sum()/n),
                            nll=float(torch.nn.functional.cross_entropy(logits[idx],labels[idx])))
        print(mode,item['behavior'],item['check'],flush=True)
        results[mode]=item
        del weights, logits, pred
    (args.dir/args.report).write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')

if __name__ == '__main__':
    main()
