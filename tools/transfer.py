"""Use Qwen2.5-1.5B-Instruct as a teacher for the native 0.5B rate archive."""
import argparse
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from bundle import bundle, digest, files
from distill import fit, model, scores, windows

DONOR=Path('models/qwen2.5-1.5b-instruct')
HASH='dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'


def teacher():
    if digest(DONOR/'tokenizer.json')!=digest(Path('models/tokenizer.json')):
        raise ValueError('Token ID mapping differs from the student')
    if digest(DONOR/'model.safetensors')!=HASH:
        raise ValueError('Unexpected teacher checkpoint')
    config=Qwen2Config.from_json_file(str(DONOR/'config.json'))
    config._attn_implementation='sdpa'
    # Load locally, with the built-in dense Qwen2 implementation. Avoid
    # allocating a second copy of the donor weights on the GPU.
    net=Qwen2ForCausalLM(config).eval().requires_grad_(False)
    missing,extra=net.load_state_dict(load_file(DONOR/'model.safetensors'),strict=False)
    if missing!=['lm_head.weight'] or extra or not config.tie_word_embeddings:
        raise ValueError('Unexpected teacher layout')
    return net.cuda()


def distill(root,source,exe):
    folder=root/'teacher'
    folder.mkdir(parents=True,exist_ok=False)
    for name in files('rate'):
        shutil.copyfile(source/name,folder/name)
    subprocess.run([exe,'recover','--dir',folder,'--mode','rate'],check=True)
    if digest(folder/'rate.safetensors')!=digest(source/'rate.safetensors'):
        raise RuntimeError('Teacher trial has a different starting point')
    torch.manual_seed(17)
    torch.set_float32_matmul_precision('high')
    args=SimpleNamespace(dir=folder,lr=.00015,reg=.05,interval=32)
    train=windows('train',320).view(160,2,-1)
    net=teacher()
    print('Teacher parameters',sum(p.numel() for p in net.parameters()),flush=True)
    val=[(b,scores(net,b)) for b in windows('validation',8).split(2)]
    student=model()
    if student.config.vocab_size!=net.config.vocab_size:
        raise ValueError('Different vocabulary size')
    fit(args,'rate',net,student,train,val)
    del net,student,val
    torch.cuda.empty_cache()
    subprocess.run([exe,'recover','--dir',folder,'--mode','rate','--distilled','1'],check=True)
    bundle(folder.resolve(),'rate-kl',exe.resolve())


def combine(root,exe):
    donor=root/'donor'
    teacher_dir=root/'teacher'
    if digest(donor/'rate.safetensors')!=digest(teacher_dir/'rate.safetensors'):
        raise RuntimeError('Donor and teacher experiments have different starting weights')
    shutil.copyfile(teacher_dir/'rate-kl.bf16',donor/'rate-kl.bf16')
    subprocess.run([exe,'recover','--dir',donor,'--mode','rate','--distilled','1'],check=True)
    if digest(donor/'rate-kl.safetensors')!=digest(teacher_dir/'rate-kl.safetensors'):
        raise RuntimeError('Combined checkpoint differs from teacher-trained student')
    bundle(donor.resolve(),'rate-kl',exe.resolve())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path('out/transfer'))
    p.add_argument('--source',type=Path,default=Path('out/rate'))
    p.add_argument('--exe',type=Path,default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--stage',choices=('all','donor','teacher','combine'),default='all')
    a=p.parse_args()
    if a.stage in ('all','donor'):
        folder=a.dir/'donor'
        folder.mkdir(parents=True,exist_ok=False)
        shutil.copyfile(a.source/'plan.bin',folder/'plan.bin')
        subprocess.run([a.exe,'rate','--dir',folder,'--donor',DONOR/'model.safetensors',
                        '--targets',a.source/'targets.safetensors','--color','tensor','--angle','126',
                        '--exposure','.78','--zoom','.88'],check=True)
        subprocess.run([a.exe,'recover','--dir',folder,'--mode','rate','--error-map','1'],check=True)
        if digest(folder/'rate.safetensors')!=digest(a.source/'rate.safetensors'):
            raise RuntimeError('Donor changed the decoded matrices')
        bundle(folder.resolve(),'rate',a.exe.resolve())
        subprocess.run([a.exe,'render','--dir',folder,'--allocation','rate','--color','tensor',
                        '--width','1800','--height','740','--angle','126','--zoom','.82',
                        '--exposure','.84'],check=True)
    if a.stage in ('all','teacher'):
        distill(a.dir,a.source,a.exe)
    if a.stage in ('all','combine'):
        combine(a.dir,a.exe)


if __name__=='__main__':
    main()
