"""Repeat the Qwen bit correction experiment in a new directory."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from bundle import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path('out/hierarchy-repeat'))
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    root=a.dir
    control=root/'rounding'
    if not a.dry_run:
        root.mkdir(parents=True,exist_ok=False)
        control.mkdir()

    def run(*params):
        args=list(map(str,params))
        print(subprocess.list2cmdline(args),flush=True)
        if not a.dry_run:
            subprocess.run(args,check=True)

    def tool(name,*params,folder=root):
        run(sys.executable,'tools/'+name+'.py','--dir',folder,*params)

    def native(name,*params):
        run('build/SpikingRenderer.exe',name,'--dir',root,*params)

    tool('neuron_calibrate')
    tool('hierarchy_targets','--step',.00059,'--damp',.05,'--windows',512)
    native('hierarchy','--controls',1,'--targets',root/'targets.safetensors',
           '--color','tensor','--angle',126,'--zoom',.88,'--exposure',.78)
    modes=['bits','local','direct']
    for mode in modes:
        native('recover','--mode',mode,'--error-map',int(mode=='bits'))
    if not a.dry_run:
        if len({digest(root/(m+'.safetensors')) for m in [*modes,'targets']})!=1:
            raise RuntimeError('Reconstruction differs from target')
    native('render','--allocation','bits','--color','tensor','--width',1800,'--height',740,
           '--angle',126,'--zoom',.82,'--exposure',.84)
    # Reproduce the vector tuning check. The published run kept the original vectors.
    tool('distill','--modes','targets','--steps',128,'--lr',.00012)
    tool('bundle','--modes',*modes)
    tool('probe','--fresh','--windows',512,'--report','fresh.json','--modes','bits')
    tool('probe','--modes','bits')
    tool('probe','--replicate','--windows',256,'--report','replication.json','--modes','bits')
    tool('probe','--confirm','--windows',256,'--report','confirmation.json','--modes','bits')
    tool('evaluate','--modes','bits')
    tool('replies','--modes','bits')
    if not a.dry_run:
        shutil.copyfile(root/'channels.npz',control/'channels.npz')
    tool('hierarchy_targets','--step',.00059,'--windows',0,folder=control)
    tool('probe','--fresh','--windows',512,'--report','fresh.json','--modes','targets',folder=control)
    tool('hierarchy_report')


if __name__=='__main__':
    main()
