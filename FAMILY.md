# Cross-model compression and training

[Scores and paired intervals](docs/results/family/scores.json) · [Two-model archive checks](docs/results/family/pairs.json) · [Training sample manifest](docs/results/family/sample.json) · [Earlier transfer experiment](TRANSFER.md)

We used **unmodified Qwen2.5-1.5B-Instruct** as the parent reference. Qwen2.5-0.5B-Instruct is a separate model. Even before compression they agreed on 65.79% of next-token choices. A claim about fidelity needs to specify which of the two is the reference.

## Prediction and generation

| Model | File MB | Parent match | 0.5B match | Accuracy | Perplexity | Exact replies | Finished |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original 1.5B parent | 3087.467 | 100.000% | 65.790% | 43.590% | 20.89 | 23 / 24 | 23 / 24 |
| Quantized 1.5B | 1316.093 | 96.199% | 65.788% | 43.520% | 21.09 | 12 / 24 | 23 / 24 |
| Original 0.5B | 988.098 | 65.790% | 100.000% | 39.342% | 30.78 | 2 / 24 | 23 / 24 |
| Quantized 0.5B | 298.589 | 65.715% | 97.178% | 39.279% | 31.02 | 4 / 24 | 21 / 24 |
| Previous 1.5B teacher run | 298.583 | 66.371% | 92.477% | 39.475% | 29.76 | 5 / 24 | 18 / 24 |
| [Output matching control](docs/results/family/control.json) | 298.583 | 66.373% | 92.476% | 39.471% | 29.76 | 5 / 24 | 18 / 24 |
| [Output and internal alignment](docs/results/family/aligned.json) | 298.583 | 66.367% | 92.476% | 39.471% | 29.78 | 5 / 24 | 19 / 24 |
| [0.5B teacher with adapters](docs/results/family/self_adapter.json) | 299.960 | 65.731% | 96.857% | 39.289% | 30.92 | 4 / 24 | 20 / 24 |
| [1.5B teacher with adapters](docs/results/family/adapter.json) | 299.960 | 68.048% | 86.140% | 40.399% | 27.14 | 3 / 24 | 18 / 24 |
| [Both losses with adapters](docs/results/family/aligned_adapter.json) | 299.960 | 68.019% | 85.968% | 40.409% | 27.13 | 3 / 24 | 18 / 24 |

Each model made 172,032 predictions across the same 1,344 disjoint WikiText-2 test windows. A match uses the highest-probability token on the same input prefix. Accuracy uses the token that actually followed. Lower perplexity means a higher average log probability for the observed text. Independent greedy generation used 24 prompts with a limit of 256 new tokens. Exact replies must match the parent through its end token. Completion only checks for an end token within that limit.

The [evaluation](tools/family_report.py) verified input hashes and decoded checkpoint hashes. It reproduced all earlier token choices for both originals, the untuned student and the [previous larger teacher run](TRANSFER.md). Each quantized model was expanded to BF16 and evaluated in FP32. MB uses 1,000,000 bytes. The two original file sizes refer to BF16 safetensors. Each model ZIP includes its entire weight representation. The executable, tokenizer and configuration are separate.

### What changed during training

The four new parent-trained student runs and the 0.5B teacher control started from the same decoded quantized matrices. Each used 40,960 training positions, 160 AdamW updates, learning rate 0.00015 for 71,552 biases and normalization values, and 1,024 validation positions. We chose the lowest validation KL divergence to each run's teacher among step zero and every 32nd update. The 0.5B teacher control uses only output matching. The matched parent control uses eager attention for the same forward path as the alignment run. The previous transfer used SDPA during training. All evaluations use SDPA.

* **Internal alignment.** [Four ridge regressions](tools/alignment.py) project the normalized 896-wide student states into the 1,536-wide parent space. The student and parent depth pairs are 6/7, 12/14, 18/21 and 24/28. We fit these projections once using the first 8,192 training positions. The additional loss is 0.3 times the sum of cosine distance between projected and parent states and squared Hellinger distance between head-averaged attention distributions. The matched control sets the multiplier to zero. All four projections are discarded.
* **Low-rank updates.** [Trainable factors](tools/adapter.py) add 688,128 BF16 values across 72 matrices. Each layer uses rank four for the MLP down projection and rank two for the attention output and value projections. The factors use learning rate 0.0006 and the same step schedule as the vectors. The [native decoder](src/neuron.cpp) checks the adapter, adds its products to the decoded weights in FP32 and rounds to BF16. A separate PyTorch implementation checks every matrix and vector against the native output. The training-only projections and parent are unnecessary at inference.

### Which change mattered?

The **1.5B teacher with adapters** had the most parent matches among students under 300 MB. Its ZIP uses 299,960,223 bytes, including a 1,376,848-byte adapter and the extra ZIP entry. The matched vector-only control uses 298,583,277 bytes. The adapter model's 117,064 parent matches and 69,500 correct predictions compare with 114,182 and 67,903 for that control.

| Comparison | Change in parent agreement, percentage points | Change in accuracy, percentage points |
|---|---:|---:|
| Internal alignment vs output control | −0.006 [−0.030, +0.019] | 0.000 [−0.016, +0.016] |
| Adapters vs output control | +1.675 [+1.552, +1.800] | +0.928 [+0.842, +1.014] |
| Both losses with adapters vs output matching with adapters | −0.028 [−0.076, +0.019] | +0.010 [−0.024, +0.044] |
| Adapters vs untuned quantized 0.5B | +2.333 [+2.187, +2.479] | +1.120 [+1.022, +1.220] |
| Adapters vs original 0.5B | +2.258 [+2.112, +2.402] | +1.058 [+0.960, +1.157] |
| 1.5B teacher vs 0.5B teacher, both with adapters | +2.316 [+2.171, +2.462] | +1.111 [+1.013, +1.210] |

The first five comparisons use the 1.5B teacher for every trained student. With or without the adapters, the paired 95% intervals for adding internal alignment include zero for both metrics. We found no clear benefit from matching intermediate states at this setting. The gains over the small controls came with tradeoffs. The parent-trained adapter student matched just 86.14% of the original 0.5B choices. Only three replies exactly matched the parent and 18 finished. The untuned quantized model had four exact replies and 21 completions.

The 0.5B teacher control lost 553 matches with the original 0.5B versus untuned quantization, falling from 97.18% to 96.86%. With the same archive size and adapter ranks, the larger teacher gave 3,985 more parent matches and 1,911 more correct predictions than the small teacher. **None of the students reached 98% agreement under 300 MB with either reference.**

The 1.5B model's own quantization changed 6,539 choices and reduced the total number correct by 119. It achieved 96.20% agreement at 1,316,093,366 bytes, well above the 300 MB budget. The original unmodified parent was still strongest on next-token accuracy and perplexity.

Intervals use the same 10,000 paired bootstrap resamples of whole windows as the [transfer study](tools/transfer_report.py). They reflect test-window variability for a single training seed. These windows and prompts have been used across several experiments. An independent corpus and a larger set of chat prompts would be needed for stronger claims.

## One spiking network for two models

The native `rate` command can now use a frozen external network for both point inference and rate coding. The experiment keeps the quantized target for each model fixed across all three storage comparisons. The small target uses the [calibrated rate plan](RATE.md) without teacher tuning. For the 1.5B control we used a uniform 0.001 step. This design isolates the network's effect on storage within each model. The two sizes use different quantization recipes.

| Training source | 0.5B alone | 1.5B alone | Both in one ZIP | Saving on pair |
|---|---:|---:|---:|---:|
| Independent networks | 298,589,124 | 1,316,093,366 | 1,614,682,588 | 0 |
| Shared 1.5B network | 298,583,277 | 1,316,093,366 | 1,614,594,175 | 88,413 |
| Shared four-size sample | 298,596,234 | 1,316,065,961 | 1,614,579,727 | 102,861 |

The shared four-size network saved **102,861 bytes (0.0064%)** versus independent coding. The standalone 1.5B ZIP shrank by 27,405 bytes while the 0.5B ZIP grew by 7,110. The rest of the saving comes from storing the 82,444-byte network once and from ZIP directory entries. Using the 1.5B network alone gave the smallest standalone 0.5B archive. All three strategies recovered the same quantized checkpoints.

The [sample builder](tools/family_sample.py) takes one contiguous block of complete rows from the embedding and four projections at each of eight evenly spaced depths in each model. It samples 68,939,136 BF16 values across 132 matrices from Qwen2.5-Instruct 0.5B, 1.5B, [3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1) and [7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28). The two larger models contribute training rows only. The manifest records the offsets, shapes and SHA-256 digests. A single 8,000-step spiking network fits the pooled sample. Each recipient retains its own neuron maps, spike parameters, entropy tables and corrections.

[Pair verification](tools/family.py) writes one uncompressed ZIP per strategy, extracts each in isolation, recovers both models and checks their SHA-256 digests. The independently trained pair contains two networks. Each shared pair stores one copy at its root. The standalone sizes above each include a full network, so adding them together gives a different total from the pair ZIP.

## Reproduce

First run the [original transfer experiment](TRANSFER.md#how-to-reproduce), including its evaluation. Use the same pinned checkpoints and Python environment, and a fresh output folder. Sampling requires a recent curl with HTTP range and response header support. The sample builder downloads only selected ranges from the pinned 3B and 7B shards.

```powershell
.\build.ps1
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
python tests/family_checks.py
python tools/family.py --dir out/family
python tools/alignment.py --dir out/family
python tools/alignment.py --dir out/family --trials self_adapter
python tools/family_report.py --dir out/family --adapters adapter aligned_adapter self_adapter
```

The native commands below assume that each ZIP has been extracted into its own directory. Use the first two for a shared pair, the third for an adapter student and the last for a student trained with vectors only.

```powershell
.\build\SpikingRenderer.exe recover --mode rate --dir pair/small --network pair/network.bin
.\build\SpikingRenderer.exe recover --mode rate --dir pair/large --network pair/network.bin
.\build\SpikingRenderer.exe recover --mode rate --dir student --distilled 1 --adapter 1
.\build\SpikingRenderer.exe recover --mode rate --dir vectors --distilled 1
```
