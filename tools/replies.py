"""Compare greedy continuations. Each model sees its own generated tokens."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from distill import ORIGINAL, model, restore


PROMPTS = [
    "Explain in one sentence why the sky is blue.",
    "What is 17 times 19? Give the number only.",
    "Write a two-line poem about a lighthouse.",
    "How do solar panels work? Use two short sentences.",
    "List three vegetables in alphabetical order.",
    "Explain the purpose of a C++ destructor in one sentence.",
    "Write a Python function to return the larger of two numbers.",
    "Translate into French: The window is open.",
    "Name the capital of Japan. Give only the city name.",
    "Write a short subject line for a postponed meeting.",
    "Sort these numbers in ascending order: 14, 2, 9, 31.",
    "Give an analogy for how a neural network learns.",
    "My dog is called Fern. What is my dog's name?",
    "Give a one-sentence definition of entropy.",
    "Name two benefits of regular backups.",
    "Complete the sequence with a single number: 3, 6, 12, 24,",
    "Write a short invitation to watch the sunrise.",
    "Describe a pencil without using the word pencil.",
    "What is the difference between RAM and disk storage?",
    "Produce a JSON array containing the first three prime numbers.",
    "Summarize this in five words: After a long delay, the train reached the station.",
    "Why might a GPU be good at matrix multiplication?",
    "Write one line of dialogue for a lost astronaut.",
    "Explain how to check if a number is even.",
]


@torch.inference_mode()
def generate(net, tok, limit):
    eos = net.config.eos_token_id
    assert tok.token_to_id('<|im_end|>') == eos
    texts = ['<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n'
             f'<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n' for q in PROMPTS]
    tok.enable_padding(direction='left', pad_id=net.config.bos_token_id, pad_token='<|endoftext|>')
    batch = tok.encode_batch(texts, add_special_tokens=False)
    ids = torch.tensor([x.ids for x in batch], device='cuda')
    mask = torch.tensor([x.attention_mask for x in batch], device='cuda')
    output = net.generate(input_ids=ids, attention_mask=mask, max_new_tokens=limit,
                          do_sample=False, num_beams=1, eos_token_id=eos,
                          pad_token_id=net.config.bos_token_id, use_cache=True)
    generated = output[:,ids.shape[1]:].tolist()
    seqs = [s[:s.index(eos)+1] if eos in s else s for s in generated]
    return seqs


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/dual'))
    p.add_argument('--modes', nargs='+', default=['pair7-kl','pair8-kl','flat8-kl'])
    p.add_argument('--limit', type=int, default=256)
    args = p.parse_args()
    torch.set_float32_matmul_precision('highest')
    tok = Tokenizer.from_file('models/tokenizer.json')
    net = model()
    report = dict(limit=args.limit, prompts=PROMPTS, modes={})
    for mode in ['original', *args.modes]:
        restore(net, ORIGINAL if mode=='original' else args.dir/f'{mode}.safetensors')
        seqs = generate(net, tok, args.limit)
        eos = net.config.eos_token_id
        if mode == 'original':
            reference = seqs
        details = []
        for a,b in zip(reference,seqs):
            prefix = next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b)))
            details.append(dict(text=tok.decode(b), ids=b, exact=a==b, common_prefix=prefix,
                                ended=b[-1]==eos))
        summary = dict(exact=sum(x['exact'] for x in details),
                       complete_exact=sum(x['exact'] and x['ended'] for x in details),
                       terminated=sum(x['ended'] for x in details))
        print(mode, summary, flush=True)
        report['modes'][mode] = {**summary,'outputs':details}
    (args.dir/'replies.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
