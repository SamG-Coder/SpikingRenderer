"""Quantization-aware functional distillation into the existing 1D stream."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as parquet
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import Qwen2Config, Qwen2ForCausalLM

ORIGINAL = Path('models/qwen2.5-0.5b-instruct.safetensors')


def corpus(split):
    lines = parquet.read_table(f'models/wikitext/{split}.parquet', columns=['text'])['text'].to_pylist()
    tok = Tokenizer.from_file('models/tokenizer.json')
    # Encode separate passages once. Joining tokens avoids giant-line tokenization.
    return np.concatenate([np.asarray(enc.ids, dtype=np.int64) for enc in tok.encode_batch(lines)])


def starts(ids, n, length=128, seed=149):
    rng = np.random.default_rng(seed)
    stride = len(ids)//n
    if stride < length+1:
        raise ValueError('Not enough input for disjoint windows')
    offsets = np.arange(n)*stride + rng.integers(stride-length,size=n)
    rng.shuffle(offsets)
    return offsets


def windows(split, n, length=128, seed=149):
    """Sample uniformly within equal strata. No window overlaps another."""
    ids = corpus(split)
    offsets = starts(ids, n, length, seed)
    return torch.from_numpy(ids[offsets[:,None] + np.arange(length+1)]).cuda()


def model():
    config = Qwen2Config.from_json_file('models/config.json')
    config._attn_implementation = 'sdpa'
    return Qwen2ForCausalLM(config).to('cuda',dtype=torch.float32).eval().requires_grad_(False)


def restore(net, path):
    missing, extra = net.load_state_dict(load_file(path,device='cuda'),strict=False)
    assert missing==['lm_head.weight'] and not extra
    assert net.lm_head.weight.data_ptr()==net.model.embed_tokens.weight.data_ptr()


def scores(net, tokens):
    return net(tokens[:,:-1],use_cache=False).logits.float().log_softmax(-1)


def kl(ref, student):
    return (ref.exp()*(ref-student)).sum(-1).mean()


def vector_bytes(net, layout):
    params = dict(net.named_parameters())
    items = sorted(((t['data_offsets'][0],key) for key,t in layout.items()
                    if key!='__metadata__' and len(t['shape'])==1))
    # PyTorch returns the tied embedding only once. All 1D names are unique.
    v=torch.cat([params[key].detach().flatten() for _,key in items])
    assert torch.isfinite(v).all()
    return v.bfloat16().view(torch.int16).cpu().numpy().tobytes()


def fit(args, name, teacher, student, train, validation):
    restore(student, args.dir/f'{name}.safetensors')
    layout=json.loads((args.dir/'layout.bin').read_bytes()[8:])
    fields=[p.requires_grad_() for p in student.parameters() if p.ndim==1]
    assert vector_bytes(student,layout)==(args.dir/'vectors.bf16').read_bytes()
    anchors=[p.detach().clone() for p in fields]
    # Keep FP32 masters. Use the exact BF16 values seen by native recovery for
    # every forward pass, with straight-through gradients through rounding.
    master=[p.detach().clone() for p in fields]
    optimizer=torch.optim.AdamW(fields,lr=args.lr,weight_decay=0,foreach=True)

    @torch.no_grad()
    def assess():
        values=[]
        for batch,target in validation:
            pred=scores(student,batch)
            values.append(float(kl(target,pred)))
        return sum(values)/len(values)

    best=assess()
    history=[dict(step=0,validation_kl=best)]
    best_step=0
    data=vector_bytes(student,layout)
    print(name, 'initial validation KL', best,flush=True)
    start=time.perf_counter()
    for i,batch in enumerate(train,1):
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            ref=scores(teacher,batch)
        pred=scores(student,batch)
        divergence=kl(ref,pred)
        # Explicit L2 penalty on the change to the recovered model.
        loss=divergence+args.reg*sum((v-base).square().mean() for v,base in zip(fields,anchors))
        loss.backward()
        value=float(divergence.detach())
        del ref, pred, loss, divergence
        if not math.isfinite(value):
            raise RuntimeError('Non-finite training divergence')
        with torch.no_grad():
            torch._foreach_copy_(fields,master)
            torch.nn.utils.clip_grad_norm_(fields,1.0)
            optimizer.param_groups[0]['lr']=args.lr*(.1+.9*math.cos(.5*math.pi*i/len(train))**2)
            optimizer.step()
            torch._foreach_copy_(master,fields)
            for p in fields:
                p.copy_(p.bfloat16())
        if i%args.interval==0 or i==len(train):
            score=assess()
            history.append(dict(step=i,training_kl_last_batch=value,validation_kl=score))
            print(name, i, 'validation KL',score,'seconds',round(time.perf_counter()-start,2),flush=True)
            if score<best:
                data=vector_bytes(student,layout)
                best_step,best=i,score
    (args.dir/f'{name}-kl.bf16').write_bytes(data)
    summary=dict(mode=name,steps=len(train),selected=best_step,lr=args.lr,reg=args.reg,
                 training_positions=train.numel()-train.shape[0]*train.shape[1],
                 validation_positions=sum(b.numel()-len(b) for b,_ in validation),history=history)
    (args.dir/f'{name}-train.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(name,'selected',best_step, 'stored bytes', len(data),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dir',type=Path,default=Path('out/dual'))
    p.add_argument('--modes',nargs='+',default=['pair6','flat6'])
    p.add_argument('--steps',type=int,default=128)
    p.add_argument('--interval',type=int,default=32)
    p.add_argument('--lr',type=float,default=0.00045)
    p.add_argument('--reg',type=float,default=.05)
    args=p.parse_args()
    torch.manual_seed(17)
    torch.set_float32_matmul_precision('high')
    batch=2
    train=windows('train',args.steps*batch).view(args.steps,batch,-1)
    val=windows('validation',8)
    teacher=model()
    restore(teacher,ORIGINAL)
    validation=[(b,scores(teacher,b)) for b in val.split(batch)]
    student=model()
    for name in args.modes:
        fit(args,name,teacher,student,train,validation)


if __name__=='__main__':
    main()
