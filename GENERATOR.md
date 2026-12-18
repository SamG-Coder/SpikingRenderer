# Generating Qwen weight corrections from spikes

[Results and paired intervals](docs/results/generator/scores.json) · [Training](tools/generator.py) · [Native decoder](src/neuron.cpp) · [Earlier adapter study](FAMILY.md)

A 0.5B student with spike-generated corrections matched **118,115 of 172,032 parent choices (68.66%)** at 299,999,966 bytes. This improves on the [earlier stored corrections](FAMILY.md) by 1,051 matches, or 0.61 percentage points. Directly stored factors at the same training step reached **68.76%**. For the spiking model the 98% target remains **50,477 choices** away. A [follow-up on chat markers](#protecting-the-chat-markers) brought the same model to 23 finished replies out of 24 at 299,991,128 bytes.

![Archive allocation and agreement with the original parent](docs/results/generator/budget.svg)

## Budget sweep

The parent is **unmodified Qwen2.5-1.5B-Instruct**. Each student uses a quantized Qwen2.5-0.5B-Instruct base with a spiking codec trained on the parent. The unmodified small checkpoint agrees with the parent on 65.79% of choices. The reference for the 98% target is the larger model throughout.

| Correction MB | Step cap | Base ZIP | Generated ZIP | Stored ZIP | Base match | Generated match | Stored match | Difference in points [95% interval] |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.38 | 160 | 298,583,277 | 299,960,511 | 299,960,223 | 65.715% | 67.866% | 68.048% | −0.182 [−0.255, −0.110] |
| 15.14 | 160 | 284,860,172 | 299,999,966 | 299,999,678 | 65.678% | 67.951% | 67.990% | −0.039 [−0.105, +0.027] |
| 34.41 | 160 | 265,488,728 | 299,896,106 | 299,895,818 | 65.653% | 67.951% | 67.978% | −0.027 [−0.095, +0.040] |
| 65.37 | 160 | 234,062,846 | 299,435,984 | 299,435,696 | 65.445% | 67.723% | 67.616% | +0.106 [+0.033, +0.178] |
| 15.14 | 640 | 284,860,172 | 299,999,966 | 299,999,678 | 65.678% | 68.659% | 68.282% | +0.377 [+0.277, +0.478] |

The table shows validation-selected checkpoints. The difference column subtracts stored agreement from generated agreement. Each number in the archive columns is the complete ZIP size in bytes, with compression disabled at the ZIP level. The figures include the spiking network, quantized matrices, entropy tables, metadata, normalization and bias vectors, correction parameters and ZIP overhead. All rows fit the strict 300,000,000-byte limit. The native executable, model configuration and tokenizer are separate. Inference here expands the weights to BF16, then runs the model in FP32. Archive size is a disk measurement.

Moving from 1.38 MB to 15.14 MB for generated corrections added 146 matches in the short runs. Moving to 34.41 MB gave the same total and 65.37 MB lost 392 matches compared with 15.14 MB. Extending training at 15.14 MB and emphasizing the parent's top choice added 1,218 matches (+0.708 points, paired 95% interval +0.598 to +0.816). The evidence favors keeping more precision in the base and training longer at this split.

Using validation-selected checkpoints, generation beat direct storage in the longer comparison by **648 matches** and **544 correct next tokens**. The selected checkpoints were at different steps. To check how that affected the result, we repeated the direct run and kept its final checkpoint. The repeat reproduced every logged training loss and validation score.

**At step 640 for both models, the stored factors won by 169 matches.** The stored model reached 118,284 of 172,032 (68.757%), leaving 50,308 additional matches to reach 98%. The paired interval for generated minus stored agreement was −0.179 to −0.021 points. The accuracy difference was −0.040 points, with an interval of −0.095 to +0.015. The apparent advantage of spike generation depended on checkpoint selection. This extra comparison used the same budget and test inputs after we had seen the primary results.

## How recovery works

1. Decode and checksum the quantized base with the existing [rate codec](RATE.md). The decoder uses the recovered weights and the stored network to compute the inputs to the learned readout.
2. For each adapted matrix, choose 128 inputs per row and 128 outputs per column using reproducible permutations. Sort each sample and run the frozen eight-tick spiking encoder on the GPU. The encoder uses the same FP16 WMMA kernels, integrate-and-fire neurons and learned 3D coordinates as the base model.
3. Each tick records 128 binary neuron states. The [CUDA kernel](src/network.cu) splits them into two groups of 64 and hashes each pattern with one of the point coordinates. Each hash selects a signed vector from its own bank. The sum of the 16 signed vectors, divided by four, forms one row of a correction factor. The column side produces the other factor. The decoder recomputes all assignments from the base. It checks a 32-bit fingerprint per matrix against the training assignments before folding the updates.
4. Multiply the two factors, add the result to the decoded matrix and round to BF16. The ZIP contains **learned readout weights**. The intermediate routing file, generated factors, full correction matrices and parent are absent. The non-matrix normalization and bias updates still use the existing 143,104-byte vector file.

The [spiking readout](tools/spike_update.py) uses half as many learned vectors as there are channels on each axis. Each vector contributes to 32 channels on average. This doubles the factor rank for a fixed number of BF16 parameters. The frozen spiking network provides the routing. Only its readout tables and the student's existing vectors are trained during distillation. The original entropy-coded correction stream for the base remains part of the archive.

## Controls and training

The direct comparison uses identical starting matrices, the same 72 projections and the same number of learned BF16 parameters at each budget. It stores low-rank factors directly, using the previous LRA1 format. The generated version uses LRS1. Its 72 extra routing checksums cost 288 bytes. The direct down-projection ranks are 4, 44, 100 and 190. Generated ranks are 8, 88, 200 and 380. Attention output and value ranks are half the corresponding down rank. The base quantization steps are 0.00094, 0.00110, 0.001375 and 0.00200, using the same calibration inputs, channel allocation and activation compensation.

The first eight runs each trained for 160 AdamW updates on the same 40,960 WikiText-2 training positions. The vector learning rate was 0.00015. The initial correction learning rate followed `0.0006 * sqrt(4 / down_rank)` for both methods. Training used the parent's full output distribution. The first sweep selected the lowest validation KL divergence on 1,024 positions among step zero and every 32nd step. The direct 1.38 MB control reproduced the previous study's decoded adapter checkpoint exactly.

The best validation KL among the generated models was 0.58472 with a 284,860,172-byte base. That determined the split for the longer comparison before test evaluation. Both methods trained for 640 steps on 163,840 positions, adding 0.12 times the cross-entropy of the parent's highest-probability token to the KL loss. Every 128 steps we measured 8,192 validation choices and chose the checkpoint with the most matches, breaking ties by KL. The generated run selected step 640 (5,558 matches) and the direct run selected step 256 (5,582). This comparison changes the data volume, training objective and selection rule together. It does not isolate the effect of any one change.

## What the test measures

The [evaluation](tools/generator_report.py) compares greedy top-token choices on identical prefixes across 1,344 non-overlapping WikiText-2 test windows. Reaching 98% requires at least 168,592 matches in 172,032 decisions. Actual accuracy counts correct predictions of the following token. Lower perplexity corresponds to higher average log probability of the observed text. The 24 chat prompts use independent greedy generation with a 256-token cap. Exact replies must match through the end token.

| Model | Parent matches | 0.5B match | Accuracy | Perplexity | Exact parent replies | Finished replies |
|---|---:|---:|---:|---:|---:|---:|
| Original 1.5B | 172,032 | 65.790% | 43.590% | 20.89 | 23 / 24 | 23 / 24 |
| Original 0.5B | 113,179 | 100.000% | 39.342% | 30.78 | 2 / 24 | 23 / 24 |
| Untuned 0.5B at 298.59 MB | 113,051 | 97.178% | 39.279% | 31.02 | 4 / 24 | 21 / 24 |
| Previous stored corrections at 1.38 MB | 117,064 | 86.140% | 40.399% | 27.14 | 3 / 24 | 18 / 24 |
| Untuned 0.5B at 284.86 MB | 112,987 | 96.716% | 39.301% | 31.02 | 0 / 24 | 8 / 24 |
| Stored, 15.14 MB, step 256 | 117,467 | 84.085% | 40.317% | 27.13 | 0 / 24 | 5 / 24 |
| Stored, 15.14 MB, step 640 | 118,284 | 84.073% | 40.673% | 26.64 | 0 / 24 | 5 / 24 |
| Generated, 15.14 MB, step 640 | 118,115 | 84.272% | 40.633% | 26.79 | 0 / 24 | 7 / 24 |

Of the 53,917 tokens where the generated model disagreed with the parent, only the parent was correct on 12,393 and only the student was correct on 7,307. On the remaining 34,217 both chose a different token from the one in the text. Matching the parent's choice and predicting the actual text measure different things.

The paired 95% intervals resample entire windows 10,000 times. They quantify sampling variation within the test set. Training used one seed, and these test windows have been used in earlier studies. Additional corpora and more prompts are needed to assess generalization. A matched direct comparison tests the whole design, including the change in rank and learning rate. It cannot establish whether spike-dependent routing is stronger than other ways to share vectors.

## Protecting the chat markers

The WikiText results hid a problem with chat. At both 34.41 MB and 65.37 MB, the students finished **zero** of 24 replies in the short runs, even though their agreement was close to that of the 15.14 MB models. In the 284.86 MB base, just 54 of the 896 coefficients were nonzero for `<|im_start|>` and 56 for `<|im_end|>` in the tied embedding and output matrix.

In an [exploratory follow-up](tools/generator_chat.py) after seeing these failures, we preserved just those two original 0.5B rows at full BF16 precision in the quantization targets. We re-encoded the base with the same codec and kept the trained corrections and vectors unchanged. Clean decoding matched the previous checkpoints byte for byte except for these rows. The two rows added 20,214 bytes to the entropy-coded stream. We saved 29,052 bytes by applying ZIP DEFLATE to the 32,288-byte layout file alone. Every other ZIP member used the original storage mode.

| Run | Protected ZIP bytes | Finished before → after | Exact parent replies before → after | Changed top choices on WikiText |
|---|---:|---:|---:|---:|
| Generated, step 640 | 299,991,128 | 7 → 23 | 0 → 5 | 0 |
| Stored, step 256 | 299,990,840 | 5 → 22 | 0 → 5 | 0 |
| Stored, step 640 | 299,990,840 | 5 → 24 | 0 → 3 | 0 |

These [measurements](docs/results/generator/chat.json) use the same 24 prompts that exposed the problem. Finishing a reply means reaching the end token within the limit. It says little about response correctness. The protected archives preserve chat behavior better on this sample.

## Reproduction

Start from the [family study](FAMILY.md#reproduce), including its baseline archives and evaluation. Use a fresh output directory. The first command group runs the eight paired trials. The second runs the selected 15.14 MB budget for longer, with additional supervision on the parent’s top choice. The final commands repeat the direct run with a fixed endpoint and preserve the chat markers in all three extended checkpoints. The scripts store expanded models and intermediate outputs locally.

```powershell
.\build.ps1
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
python tests/family_checks.py
python tools/generator.py --dir out/generator

python tools/generator.py --dir out/generator --scales small --steps 640 --top --stage train
python tools/generator.py --dir out/generator --scales small --steps 640 --top --stage pack
python tools/generator.py --dir out/generator --scales small --types direct --steps 640 --top --last --stage train
python tools/generator.py --dir out/generator --scales small --types direct --steps 640 --top --last --stage pack
python tools/generator_report.py --dir out/generator --reuse --extra spike_small_640_top direct_small_640_top direct_small_640_top_last
python tools/generator_chat.py --dir out/generator
python tools/generator_chart.py out/generator/scores.json out/generator/budget.svg
```

The `--reuse` option uses existing choices only when the checkpoint hash, test inputs and prompts match. Omit it to rescore every control. For recovery, extract a trial's `rate-kl-adapter.zip` to a new directory and run the same command for either format.

```powershell
.\build\SpikingRenderer.exe recover --dir extracted --mode rate --distilled 1 --adapter 1
Get-FileHash extracted/rate-kl-adapter.safetensors
```

For each trained student the packer compares every reconstructed matrix and vector with a separate PyTorch calculation. For the chat follow-up it constructs an independent reference by replacing only the two rows of each verified student. It then extracts the ZIP in isolation and verifies the final SHA-256. The training feature file `spikes.bin` is excluded from every archive.
