"""Choose BF16 reconstruction targets on the channel grid using training activations."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from distill import ORIGINAL, model, restore, windows, scores, kl
from neuron_plan import plan, tags, quantize


def shared(key):
    # Identical inputs to the three attention projections and to gate/up.
    return key.replace('k_proj.', 'q_proj.').replace('v_proj.', 'q_proj.').replace('up_proj.', 'gate_proj.')


def moments(net, count):
    grams = {}
    handles = []

    def hook(name):
        def record(module, inputs):
            x = inputs[0].flatten(0, 1).float()
            grams[name].addmm_(x.T, x)
        return record

    for name, module in net.named_modules():
        key = name+'.weight'
        if name.startswith('model.layers.') and isinstance(module,torch.nn.Linear) and shared(key)==key:
            grams[key] = torch.zeros((module.in_features,)*2,device='cuda')
            handles.append(module.register_forward_pre_hook(hook(key)))
    try:
        for batch in windows('train',count,seed=1679).split(8):
            net.model(batch[:,:-1],use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return grams


def compensate(x, row, col, step, gram, damp):
    # Blockwise inverse-Hessian error feedback with a fixed per-weight grid.
    # Relative diagonal damping regularizes outliers without coupling channel units.
    diag = gram.diagonal()
    order = diag.argsort(descending=True)
    h = gram[order][:,order]
    h.diagonal().add_(damp*diag[order].clamp_min(diag.mean()*1e-4))
    upper = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)),upper=True)
    w = x.cuda().float()[:,order].contiguous()
    grid = (step*torch.exp2(-.25*tags(row,col)))[:,order].contiguous()
    result = torch.empty_like(w)
    width = w.shape[1]
    for first in range(0,width,128):
        end = min(first+128,width)
        error = torch.empty_like(w[:,first:end])
        for i in range(first,end):
            original = w[:,i]
            delta = grid[:,i]
            target = ((original/delta).round()*delta).bfloat16().float()
            result[:,i] = target
            e = (original-target)/upper[i,i]
            error[:,i-first] = e
            if i+1 < end:
                w[:,i+1:end].addcmul_(e[:,None],upper[i,i+1:end],value=-1.)
        if end < width:
            w[:,end:].addmm_(error,upper[first:end,end:],alpha=-1.)
    return result[:,order.argsort()].bfloat16()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path('out/hierarchy'))
    p.add_argument('--step',type=float,default=.00059)
    p.add_argument('--floor',type=float,default=.003)
    p.add_argument('--smoothing',type=float,default=.95)
    p.add_argument('--damp',type=float,default=.05)
    p.add_argument('--windows',type=int,default=512,help='Number of 128-token training windows. Zero disables feedback.')
    a = p.parse_args()
    if min(a.step,a.floor,a.damp)<=0 or a.windows<0:
        p.error('Need a positive step, floor and damping and nonnegative window count')
    torch.manual_seed(545)
    torch.set_float32_matmul_precision('highest')
    net = model()
    restore(net,ORIGINAL)
    grams = moments(net,a.windows) if a.windows else {}
    print('Collected',len(grams),'input moments',flush=True)
    start = time.perf_counter()
    path = a.dir/'targets.safetensors'
    shutil.copyfile(ORIGINAL,path)
    with path.open('r+b') as dst, (a.dir/'plan.bin').open('wb') as table:
        header = json.loads(dst.read(int.from_bytes(dst.read(8),'little')))
        offset = dst.tell()
        for i,(key,x,row,col) in enumerate(plan(a.dir,a.smoothing,a.floor)):
            assert tuple(x.shape)==(len(row),len(col))
            table.write(row.tobytes()+col.tobytes())
            dst.seek(offset+header[key]['data_offsets'][0])
            if shared(key) in grams:
                target = compensate(x,row,col,a.step,grams[shared(key)],a.damp)
            else:
                target = quantize(x,row,col,a.step)
            target.masked_fill_(target==0,0)  # canonical positive zero
            if not torch.isfinite(target).all():
                raise ValueError('Nonfinite target for '+key)
            dst.write(target.contiguous().view(torch.int16).cpu().numpy().tobytes())
            if i%14==0:
                print(i,key,round(time.perf_counter()-start,2),'seconds',flush=True)
    del grams
    student = model()
    restore(student,path)
    agree = 0
    divergence = []
    for b in windows('validation',32,seed=155).split(2):
        teacher,pred = scores(net,b),scores(student,b)
        agree += int((teacher.argmax(-1)==pred.argmax(-1)).sum())
        divergence.append(float(kl(teacher,pred)))
    report = dict(step=a.step, floor=a.floor, smoothing=a.smoothing, damping=a.damp,
                  training_positions=a.windows*128, validation_positions=4096,
                  validation_matches=agree, validation_kl=float(np.mean(divergence)))
    print(report,flush=True)
    (a.dir/'targets.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
