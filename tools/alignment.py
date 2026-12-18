"""Match hidden states and attention across Qwen widths without storing the projections."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from adapter import Adapters, verify
from bundle import bundle, digest, files
from distill import ORIGINAL, fit, kl, model, restore, scores, windows
from transfer import teacher

# One-based residual stream depths at equal fractions of each network.
DEPTHS = [(6, 7), (12, 14), (18, 21), (24, 28)]
WEIGHT = {'control': 0., 'aligned': .3, 'adapter': 0., 'aligned_adapter': .3}


def states(output, index):
    return torch.stack([F.normalize(output.hidden_states[pair[index]].flatten(0, 1), dim=-1)
                        for pair in DEPTHS])


def attention(output, index):
    # Average the heads first. Qwen 0.5B and 1.5B have different head counts.
    return torch.stack([output.attentions[pair[index]-1].mean(1) for pair in DEPTHS])


def project(x, y, ridge=.1):
    gram = x.transpose(1, 2) @ x
    gram.diagonal(dim1=1, dim2=2).add_(ridge * x.size(1)/x.size(2))
    return torch.linalg.solve(gram, x.transpose(1, 2) @ y)


@torch.no_grad()
def calibrate(parent, student, batches):
    x, y = [], []
    for b in batches:
        x.append(states(student.model(b[:, :-1], output_hidden_states=True, use_cache=False), 0))
        y.append(states(parent.model(b[:, :-1], output_hidden_states=True, use_cache=False), 1))
    return project(torch.cat(x, 1), torch.cat(y, 1))


class Alignment:
    def __init__(self, mapping, weight):
        self.mapping = mapping
        self.weight = weight
        self.history = []

    def __call__(self, parent, student, batch):
        def observe(net, index):
            out = net(batch[:, :-1], use_cache=False, output_hidden_states=True, output_attentions=True)
            return out.logits.float().log_softmax(-1), states(out, index), attention(out, index)

        with torch.no_grad():
            ref, target, att = observe(parent, 1)
        pred, x, a = observe(student, 0)
        divergence = kl(ref, pred)
        cosine = F.cosine_similarity(x @ self.mapping, target, dim=-1).mean()
        # Squared Hellinger distance. The epsilon avoids infinite gradients at masked keys.
        distance = .5*((a+1e-10).sqrt()-(att+1e-10).sqrt()).square().sum(-1).mean()
        self.history.append(torch.stack([cosine, distance]).detach())
        return divergence, divergence + self.weight*(1-cosine+distance)


def run(root, source, exe, trials):
    torch.manual_seed(17)
    torch.set_float32_matmul_precision('high')
    train = windows('train', 320).view(160, 2, -1)
    same = trials == ['self_adapter']
    if same:
        parent = model()
        restore(parent, ORIGINAL)
    else:
        parent = teacher()
    student = model()
    # Match the forward path in both trials, including attention materialization.
    for net in (parent, student):
        net.config._attn_implementation = 'eager'
    restore(student, source/'rate.safetensors')
    mapping = None
    if not same:
        mapping = calibrate(parent, student, train[:32])
        print('Fitted', tuple(mapping.shape), 'on 8192 training positions', flush=True)
    val = [(b, scores(parent, b)) for b in windows('validation', 8).split(2)]
    for trial in trials:
        directory = root/trial
        directory.mkdir(parents=True, exist_ok=False)
        for name in files('rate'):
            shutil.copyfile(source/name, directory/name)
        shutil.copyfile(source/'rate.safetensors', directory/'rate.safetensors')
        args = SimpleNamespace(dir=directory, lr=.00015, reg=.05, interval=32)
        torch.manual_seed(17)
        weight = 0. if same else WEIGHT[trial]
        adapters = Adapters() if trial.endswith('adapter') else None
        objective = None if same else Alignment(mapping, weight)
        fit(args, 'rate', parent, student, train, val, objective, adapters)
        log = directory/'rate-train.json'
        report = json.loads(log.read_text())
        if not same:
            history = torch.stack(objective.history).view(-1, 32, 2).mean(1).tolist()
            for interval, (cos, dist) in zip(report['history'][1:], history, strict=True):
                interval.update(mean_projected_cosine=cos, mean_attention_hellinger_squared=dist)
        report.update(depths=[] if same else DEPTHS, projection_positions=0 if same else 8192, auxiliary_weight=weight,
                      source_sha256=digest(source/'rate.safetensors'))
        log.write_text(json.dumps(report, indent=2)+'\n')
    del parent, student, val, mapping, objective
    torch.cuda.empty_cache()
    for trial in trials:
        folder = root/trial
        extra = ['--adapter', '1'] if trial.endswith('adapter') else []
        subprocess.run([exe, 'recover', '--dir', folder, '--mode', 'rate', '--distilled', '1', *extra], check=True)
        if extra:
            verify(folder)
        bundle(folder.resolve(), 'rate-kl-adapter' if extra else 'rate-kl', exe.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=Path('out/family'))
    parser.add_argument('--source', type=Path, default=Path('out/transfer/donor'))
    parser.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    parser.add_argument('--trials', nargs='+', choices=[*WEIGHT, 'self_adapter'], default=list(WEIGHT))
    args = parser.parse_args()
    if 'self_adapter' in args.trials and args.trials != ['self_adapter']:
        parser.error('Run the 0.5B teacher control separately with --trials self_adapter')
    run(args.dir, args.source, args.exe, args.trials)
