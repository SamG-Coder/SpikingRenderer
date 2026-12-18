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


def fit(args, name, teacher, student, train, validation, objective=None, adapters=None):
    source=getattr(args,'source',args.dir)
    restore(student, source/f'{name}.safetensors')
    layout=json.loads((source/'layout.bin').read_bytes()[8:])
    fields=[p.requires_grad_() for p in student.parameters() if p.ndim==1]
    assert vector_bytes(student,layout)==(source/'vectors.bf16').read_bytes()
    groups=[dict(params=fields,lr=args.lr)]
    if adapters is not None:
        factors=adapters.install(student,layout)
        groups.append(dict(params=factors,lr=adapters.lr))
        fields=fields+factors
    anchors=[p.detach().clone() for p in fields]
    # Keep FP32 masters. Use the exact BF16 values seen by native recovery for
    # every forward pass, with straight-through gradients through rounding.
    master=[p.detach().clone() for p in fields]
    optimizer=torch.optim.AdamW(groups,lr=args.lr,weight_decay=0,foreach=True)
    rates=[group['lr'] for group in optimizer.param_groups]

    @torch.no_grad()
    def assess():
        values=[]
        for batch,target in validation:
            pred=scores(student,batch)
            values.append(float(kl(target,pred)))
        return sum(values)/len(values)

    @torch.no_grad()
    def criterion(entry):
        # Prefer more validation matches, using KL to break ties.
        decision=getattr(args,'decision',None)
        if decision is None:
            return (entry['validation_kl'],)
        batches,targets=decision
        correct=sum((scores(student,b).argmax(-1)==y).sum()
                    for b,y in zip(batches,targets,strict=True))
        entry.update(validation_matches=int(correct),decision_positions=targets.numel())
        return (-entry['validation_matches'],entry['validation_kl'])

    initial=assess()
    history=[dict(step=0,validation_kl=initial)]
    best=criterion(history[0])
    best_step=0
    data=vector_bytes(student,layout)
    if adapters is not None:
        update=adapters.snapshot()
    print(name, 'initial validation KL', initial,flush=True)
    start=time.perf_counter()
    for i,batch in enumerate(train,1):
        optimizer.zero_grad(set_to_none=True)
        if objective is None:
            with torch.no_grad():
                ref=scores(teacher,batch)
            pred=scores(student,batch)
            divergence=kl(ref,pred)
            del ref, pred
            loss=divergence
        else:
            divergence,loss=objective(teacher,student,batch)
        # Explicit L2 penalty on the change to the recovered model.
        loss=loss+args.reg*sum((v-base).square().mean() for v,base in zip(fields,anchors))
        loss.backward()
        value=float(divergence.detach())
        del loss, divergence
        if not math.isfinite(value):
            raise RuntimeError('Non-finite training divergence')
        with torch.no_grad():
            torch._foreach_copy_(fields,master)
            torch.nn.utils.clip_grad_norm_(fields,1.0)
            for group,rate in zip(optimizer.param_groups,rates):
                group['lr']=rate*(.1+.9*math.cos(.5*math.pi*i/len(train))**2)
            optimizer.step()
            torch._foreach_copy_(master,fields)
            for p in fields:
                p.copy_(p.bfloat16())
        if i%args.interval==0 or i==len(train):
            score=assess()
            history.append(dict(step=i,training_kl_last_batch=value,validation_kl=score))
            print(name, i, 'validation KL',score,'seconds',round(time.perf_counter()-start,2),flush=True)
            candidate=criterion(history[-1])
            if candidate<best or (getattr(args,'last',False) and i==len(train)):
                data=vector_bytes(student,layout)
                if adapters is not None:
                    update=adapters.snapshot()
                best_step,best=i,candidate
    (args.dir/f'{name}-kl.bf16').write_bytes(data)
    summary=dict(mode=name,steps=len(train),selected=best_step,lr=args.lr,reg=args.reg,
                 training_positions=train.numel()-train.shape[0]*train.shape[1],
                 validation_positions=sum(b.numel()-len(b) for b,_ in validation),history=history)
    if adapters is not None:
        from adapter import packet
        update=packet(update)
        (args.dir/'adapter.bin').write_bytes(update)
        summary.update(ranks=adapters.ranks,adapter_lr=adapters.lr,adapter_bytes=len(update))
        adapters.uninstall()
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
