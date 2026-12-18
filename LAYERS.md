# Fitting the compressed 1.5B model layer by layer

[Earlier direct compression](PARENT.md) · [Scores and paired intervals](docs/results/layers/scores.json) · [Independent recount](docs/results/layers/audit.json)

Fitting the scale values already present in the archive brought the spiking reconstruction to **82,944 of 172,032 choices (48.214%)** from the original Qwen2.5-1.5B-Instruct. The complete ZIP still occupies 299,999,934 bytes. The model would need another 85,648 matches for 98%. None of the compressed 1.5B models finished any of the 24 chat prompts in 256 tokens.

| Allocation | Corrections | ZIP bytes | Parent agreement | Next-token accuracy | Perplexity |
|---|---|---:|---:|---:|---:|
| Original | None | 294,124,522 | 0.146% | 0.102% | 266,112 |
| Reallocated | None | 294,124,522 | 0.094% | 0.051% | 241,158 |
| Reallocated and fitted | None | 294,124,522 | 36.207% | 22.437% | 197.20 |
| Original | Generated | 299,999,934 | 45.699% | 28.330% | 79.38 |
| Reallocated | Generated | 299,999,934 | 43.237% | 26.988% | 90.82 |
| Reallocated and fitted | Generated | 299,999,934 | **48.214%** | **29.471%** | 69.87 |
| Original | Stored | 299,917,056 | 45.795% | 28.385% | 78.51 |
| Reallocated and fitted | Stored | 299,917,056 | 48.157% | 29.431% | **69.75** |

The precision change alone lost 4,236 matches with generated corrections. Adding the scale fit to that allocation recovered 8,563 matches (+4.978 percentage points, paired 95% interval +4.753 to +5.201). The net improvement over the original generated model was 4,327 (+2.515 points, +2.314 to +2.718). The new generated and stored models differed by 98 matches (+0.057 points, −0.063 to +0.177). This comparison gives no clear advantage to either correction method.

## What changed

1. [Reallocation](tools/layer_budget.py) moved 4,945,920 bytes to ten projections. The three MLP matrices in each of the first three blocks and the down projection in block 26 received 14 bits per eight weights. Block 26 had the highest remaining down-projection calibration error. To fund the increase, the encoder tried the other 12-bit matrices at 11 bits and selected the 23 with the smallest increase in relative output error. Embeddings, codebooks and the spiking network stayed fixed.
2. [Scale fitting](tools/layer_fit.py) kept every packed index and sign. For each of the 28 blocks, the student saw the outputs of its already fitted predecessors. The target was the output from the original model running on its own hidden states. Training minimized token-averaged relative squared error with a penalty on log-scale changes. The fit used 128 AdamW updates per block on 65,536 WikiText-2 training positions and selected by error on 4,096 validation positions. The forward pass rounds scales to FP16 and weights to BF16. Of 1,154,048 existing scale values, 1,150,984 changed.
3. Each corrected model then received the [same 512-step training](tools/parent_train.py) using 131,072 training positions and 8,192 validation positions. Scale fitting adds calibration work. We did not try fitting the original allocation without reallocation, so the data cannot establish whether the precision change was necessary.
4. The independent encoder and C++ decoder agreed on all 338 base tensors, including signed zeros. Each ZIP passed a clean extraction and recovery. The [comparison](tools/layer_report.py) checks unchanged indices, byte budgets, test inputs and original control results.

These are exploratory comparisons using one training seed and the same 1,344 WikiText-2 test windows as the earlier study. Intervals resample paired windows 10,000 times. They exclude variation across training runs. Next-token accuracy scores the actual following text. Agreement scores the parent's greedy choice. The ZIP holds weight data. Evaluation expands it to BF16 and runs inference in FP32.

## Reproduce

Start with the completed [parent experiment](PARENT.md) including its calibration files, teacher cache and test measurements. Use the same Python environment and native build.

```powershell
python tools/layer_budget.py
python tools/parent_train.py --dir out/layers/shift --stage train --teacher-cache out/parent/teacher.pt --methods spike
python tools/parent_pack.py --dir out/layers/shift --methods base spike
python tools/layer_fit.py
python tools/parent_train.py --dir out/layers/fit --stage train --teacher-cache out/parent/teacher.pt --methods spike direct
python tools/parent_pack.py --dir out/layers/fit --methods base spike direct
python tools/layer_report.py --reuse
```

The generated model is `out/layers/fit/spike/parent-kl-adapter.zip`. Extract it to an empty directory and use the [parent recovery command](PARENT.md) with `--distilled 1 --adapter 1`.
