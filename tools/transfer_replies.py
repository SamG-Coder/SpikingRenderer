"""Compare independent greedy continuations to both unmodified models."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from distill import ORIGINAL, model, restore
from replies import PROMPTS, generate
from transfer import teacher


def matches(a,b,eos):
    return sum(x==y and x[-1]==eos for x,y in zip(a,b))


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('out/rate'))
    parser.add_argument('--dir',type=Path,default=Path('out/transfer'))
    a=parser.parse_args()
    tok=Tokenizer.from_file('models/tokenizer.json')
    eos=tok.token_to_id('<|im_end|>')
    torch.set_float32_matmul_precision('highest')
    large=teacher()
    sequences={'large':generate(large,tok,256)}
    del large
    torch.cuda.empty_cache()
    student=model()
    for name,path in [('original',ORIGINAL),('baseline',a.source/'rate.safetensors'),
                      ('same_teacher',a.source/'rate-kl.safetensors'),
                      ('large_teacher',a.dir/'teacher'/'rate-kl.safetensors')]:
        restore(student,path)
        sequences[name]=generate(student,tok,256)
        print('Generated',name,flush=True)
    control=json.loads((a.source/'replies.json').read_text())
    for name,prior in [('original','original'),('baseline','rate')]:
        assert sequences[name]==[o['ids'] for o in control['modes'][prior]['outputs']]
    report=dict(prompts=PROMPTS,limit=256,models={})
    for name,seq in sequences.items():
        summary=dict(parent_exact=matches(seq,sequences['large'],eos),
                     original_exact=matches(seq,sequences['original'],eos),
                     completed=sum(s[-1]==eos for s in seq))
        print(name,summary,flush=True)
        report['models'][name]=dict(**summary,outputs=[tok.decode(s) for s in seq])
    (a.dir/'replies.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
