# Direct compression of Qwen2.5-1.5B-Instruct

[Measurements and archive checks](docs/results/parent/scores.json) · [Python encoder](tools/parent_vq.py) · [C++ decoder](src/parent.inl) · [Training](tools/parent_train.py) · [Evaluation](tools/parent_report.py)

The compressed parent with spiking corrections agreed with unmodified Qwen2.5-1.5B-Instruct on **78,617 of 172,032 test decisions (45.699%)** at **299,999,934 bytes**. This leaves 89,975 additional matches to reach 98%. Directly stored corrections reached **45.795%**. Their lead of 165 matches is small and the paired 95% interval includes zero. All five compressed models failed to finish any of the 24 chat prompts. These archives are experimental and unsuitable for chat.

![Direct parent compression, validation curves and hidden state similarity](docs/results/parent/comparison.svg)

## What is inside the archives?

All five candidates reconstruct the **1,543,714,304 parameters** of the 28-layer parent. The original [pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) occupies 3,087,467,144 bytes. The 300,000,000-byte ceiling allows less than 1.555 bits per parameter including all metadata. Each ZIP uses stored entries with no ZIP-level compression. The native decoder, tokenizer and model configuration are separate. The archive expands to BF16 and evaluation uses FP32. The file sizes measure disk storage. Running the expanded models requires more memory.

| Component | Spiking ZIP bytes | Conventional VQ ZIP bytes |
|---|---:|---:|
| 196 projection matrices including codebooks, scales and indices | 247,127,604 | 253,115,952 |
| Shared input and output embedding | 46,668,164 | 46,555,268 |
| Biases and normalization values | 289,792 | 289,792 |
| Spiking encoder | 82,444 | 0 |
| Readout tables and routing checksums | 5,792,768 | 0 |
| Tensor layout | 38,536 | 38,536 |
| ZIP overhead | 626 | 426 |
| **Complete ZIP** | **299,999,934** | **299,999,974** |

The conventional vector quantization (VQ) control spent its additional space on finer MLP gate projections. The files differ by 40 bytes. The spiking model combines VQ with a learned correction generator. Its encoder was trained on the 1.5B parent in the [family study](FAMILY.md). It uses sampled rows and columns of the **reconstructed 1.5B matrices**, the original eight-tick spiking dynamics and learned 3D points to regenerate two low-rank factors for each of 84 projections. The training feature file, original weights and generated factors are absent from the ZIP.

## Results

| Method | Bytes | Parent matches | Agreement | Accuracy | Perplexity | Finished | Exact replies |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original 1.5B | 3,087,467,144 | 172,032 | 100.000% | 43.590% | 20.89 | 23 / 24 | 23 / 24 |
| Untuned base | 294,124,522 | 252 | 0.146% | 0.102% | 266,112.36 | 0 / 24 | 0 / 24 |
| Full-budget VQ | 299,999,974 | 319 | 0.185% | 0.123% | 252,086.12 | 0 / 24 | 0 / 24 |
| VQ + tuned vectors | 299,999,978 | 53,449 | 31.069% | 19.692% | 217.38 | 0 / 24 | 0 / 24 |
| Stored corrections | 299,917,056 | 78,782 | 45.795% | 28.385% | 78.51 | 0 / 24 | 0 / 24 |
| Spiking corrections | 299,999,934 | 78,617 | 45.699% | 28.330% | 79.38 | 0 / 24 | 0 / 24 |

Agreement counts the times a reconstruction and the original 1.5B model chose the same most likely next token on an identical prefix. Accuracy counts the times that choice was the actual next token. Lower perplexity is better. Each model processed the same 172,032 decisions in 1,344 disjoint WikiText-2 test windows. Reaching 98% would require 168,592 matching choices. Independent generation used 24 chat prompts with a limit of 256 new tokens. A finished reply reached the end token within the limit. An exact reply also matched the parent through that token.

| Comparison | Parent agreement change in points [95% interval] | Accuracy change in points [95% interval] |
|---|---:|---:|
| Spiking vs full-budget VQ | +45.514 [+45.140, +45.893] | +28.207 [+27.862, +28.558] |
| Spiking vs tuned vectors | +14.630 [+14.361, +14.900] | +8.638 [+8.425, +8.847] |
| Spiking vs stored corrections | −0.096 [−0.264, +0.071] | −0.056 [−0.177, +0.067] |

Training recovered a substantial fraction of the parent’s behavior. The gain over untuned VQ combines training, different precision allocation and the correction mechanism. The closest control uses the same base, optimizer, examples, number of updates and number of learned parameters. Its results give no clear evidence that generating the factors from spikes beats storing them directly.

The intervals use 10,000 paired resamples of the same test windows. They describe variation across windows for one training seed. The corpus and prompts were used in previous experiments. The [earlier 0.5B student](GENERATOR.md) matched the same parent on 68.66% of these positions under 300 MB, with a different architecture and training schedule. The [previous 1.5B quantization](FAMILY.md) achieved 96.20% at 1,316,093,366 bytes.

The [independent recount](docs/results/parent/audit.json) shows that the untuned 294.12 MB base chose token 4518 at 143,250 of the 172,032 positions. The full-budget VQ control chose that token 141,304 times. Neither finished a single chat reply. This collapse explains why the much stronger trained controls are important for interpreting the results.

## How the controls work

* **Untuned base.** The correction models both start with the same 294,124,522-byte base. Its untuned measurement establishes the starting point for recovery.
* **Full-budget quantization.** Each group of eight MLP weights receives a 12-bit vector index. Attention uses 14-bit indices. This is the conventional control without any distillation. Its result applies to this particular low-bit quantizer.
* **Tuned vectors.** Start with full-budget VQ and train only the existing 144,896 biases and normalization values against the unmodified parent. The vector file stays the same length.
* **Stored corrections.** Use 11-bit gate indices in the smaller base. Train the vectors and store BF16 low-rank factors directly. The down, output and value ranks are 8, 4 and 4.
* **Spiking corrections.** Use the same smaller base, train the vectors and replace the stored factors with shared readouts. Each channel combines 16 signed vectors selected by its spike patterns and learned coordinates. The [readout](tools/spike_update.py) uses half as many vectors as channels, giving ranks of 16, 8 and 8 with the same number of learned scalar parameters as the stored control. The full network, its ZIP entry and 84 checksums cost 82,878 additional bytes.

The encoder collects second moments from 65,536 training positions. It balances input and output scales, mixes groups of 128 columns with signed Walsh-Hadamard transforms and quantizes eight weights at a time. Shared codebooks are fitted to standard normal samples. Inverse-Hessian feedback adjusts the remaining groups after each selection. A second sweep revisits the indices using the input covariance. The final row scale minimizes the squared output error within a fixed range. The tables and scales are FP16. Indices are bit packed.

The tied embedding uses 1, 2 or 4 bits per weight with a fitted scale per row. Input frequency, estimated output probability and top-two counts from training text determine precision. The original BF16 rows for the three special tokens with IDs 151643, 151644 and 151645 are preserved in every candidate.

All three trained models use 512 AdamW updates, 131,072 training positions and a maximum learning rate of 0.0008. Training minimizes KL divergence to the full parent distribution plus 0.12 times cross-entropy on its top choice. Caching the parent’s final hidden states lets us compute the entire output distribution during training without loading two full networks onto the GPU. Validation uses 8,192 positions every 128 steps including step zero. The selection rule maximizes matches, breaking ties by lower KL. Every run selected the last step.

## Where the errors accumulated

We separately compressed either the tied embedding or the transformer projections, keeping the other part at full precision. Both hybrids exceed the budget. This diagnostic used 2,048 validation positions and no extra training.

| Quantized components | Parent matches | Agreement |
|---|---:|---:|
| Tied embedding alone | 1,540 | 75.20% |
| Transformer projections alone | 5 | 0.24% |
| Both, full-budget VQ | 2 | 0.10% |
| Both, with trained spiking corrections | 909 | 44.38% |

In full-budget VQ, mean hidden-state cosine similarity to the original fell from 0.776 after the second block to 0.242 after the third. The spiking reconstruction retained 0.680 after the third block. This identifies an early point of divergence. It does not establish that one layer alone caused the failure. A follow-up could reallocate precision toward the first three layers and measure the effect with the same controls.

## Reproduce

Start with the [family study](FAMILY.md#reproduce) including its pinned checkpoints, trained 1.5B network and evaluation. Use a fresh output directory and enough working space for the expanded checkpoints, reference files and activation statistics. This run used an RTX 5080.

```powershell
.\build.ps1
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
python tests/family_checks.py -v
python tools/parent_calibrate.py
python tools/parent_vq.py
python tools/parent_train.py
python tools/parent_pack.py
python tools/parent_report.py --reuse
python tools/parent_audit.py
python tools/parent_chart.py out/parent/scores.json out/parent/comparison.svg
```

The [packer](tools/parent_pack.py) compares the native base reconstruction with the encoder’s independent reference, checks every changed and unchanged weight, extracts each ZIP in isolation and compares the decoded SHA-256 with the tested checkpoint. The evaluation verifies the archives, checkpoint hashes and inputs. The optional `--reuse` flag reuses cached choices when those inputs, prompts and decoded weights match. Remove the flag for fresh inference.

To recover a model, extract its ZIP to an empty directory called `extracted`. Choose the command corresponding to the archive.

```powershell
# Spiking or directly stored corrections
.\build\SpikingRenderer.exe recover --dir extracted --mode parent --distilled 1 --adapter 1
# Tuned vectors
.\build\SpikingRenderer.exe recover --dir extracted --mode parent --distilled 1
# Conventional quantization or untuned base
.\build\SpikingRenderer.exe recover --dir extracted --mode parent
```

The C++ decoder writes `parent-kl-adapter.safetensors`, `parent-kl.safetensors` or `parent.safetensors` respectively. The spiking version checks the recalculated routing fingerprint of every adapted matrix before applying the learned corrections. GPU portability beyond the tested setup has not been established.
