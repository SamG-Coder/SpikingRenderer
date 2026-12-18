"""Reproduce both rate models, matched-weight controls and held-out evaluation."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path('out/rate-repeat'))
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    root=a.dir
    baseline=root/'baseline'
    quality=root/'quality'
    if not a.dry_run:
        root.mkdir(parents=True,exist_ok=False)
        baseline.mkdir()
        quality.mkdir()

    def run(*params):
        cmd=list(map(str,params))
        print(subprocess.list2cmdline(cmd),flush=True)
        if not a.dry_run:
            subprocess.run(cmd,check=True)

    def tool(name,*params,folder=root):
        run(sys.executable,'tools/'+name+'.py','--dir',folder,*params)

    def native(folder,action,*params):
        run('build/SpikingRenderer.exe',action,'--dir',folder,*params)

    def score(folder,name,suffix):
        for option,n in [('reserved',256),('fresh',512)]:
            tool('probe','--'+option,'--windows',n,'--modes',name,'--report',option+suffix+'.json',folder=folder)

    tool('neuron_calibrate')
    tool('rate_calibrate')
    tool('rate_targets')
    if not a.dry_run:
        shutil.copyfile(root/'channels.npz',quality/'channels.npz')
        shutil.copyfile(root/'plan.bin',baseline/'plan.bin')
    tool('hierarchy_targets','--step',.000632,'--floor',.002,'--windows',1024,'--damp',.032,folder=quality)
    for folder in (root,baseline,quality):
        target=(root if folder==baseline else folder)/'targets.safetensors'
        native(folder,'hierarchy' if folder==baseline else 'rate','--targets',target,
               '--controls',int(folder==root),'--color','tensor','--angle',126,'--exposure',.78,'--zoom',.88)
        modes=['rate','tuned','bits','direct'] if folder==root else ['bits' if folder==baseline else 'rate']
        for mode in modes:
            native(folder,'recover','--mode',mode,'--error-map',int(mode=='rate'))
        tool('bundle','--modes',*modes,folder=folder)
        if folder==baseline:
            continue
        native(folder,'render','--allocation','rate','--color','tensor','--width',1800,'--height',740,
               '--angle',126,'--zoom',.82,'--exposure',.84)
        score(folder,'rate','')
        tool('evaluate','--modes','rate',folder=folder)
        tool('replies','--modes','rate',folder=folder)
    tool('distill','--modes','rate','--steps',160,'--lr',.00015)
    native(root,'recover','--mode','rate','--distilled',1)
    tool('bundle','--modes','rate-kl')
    score(root,'rate-kl','-kl')
    tool('rate_compare')
    tool('rate_report')


if __name__=='__main__':
    main()
