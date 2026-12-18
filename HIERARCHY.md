# SpikingRenderer

> This report records a local run. The repository includes measurements and images. Generate the model files under `out/` before using the recovery commands or viewer. See the [setup guide](README.md#quick-start).

[Archive manifest and hashes](docs/results/hierarchy/bits.verify.json) · [Audit](docs/results/hierarchy/summary.json) · [Viewer](ViewHierarchy.cmd) · [Eight-second orbit](docs/results/hierarchy/orbit.mp4)

The cross-layer archive takes **347,388,308 bytes**. Its reconstructed [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors) matched **136,784 of 139,264** teacher next-token choices, or **98.22%**. The size is 5.625 bits per original parameter, including the ZIP container. The experiment ran on one RTX 5080.

![Learned neuron chunks at left and prediction errors per weight at right](docs/results/hierarchy/bits.png)

The left panel colors the learned locations by tensor family. The right panel uses the same points and counts the wrong bit decisions in each 128-weight chunk. Blue means an average of one or fewer corrections per weight and gold means 3.75 or more. Overlapping points add light. The vectors are omitted from the error panel. The overlay reports error counts, which have different storage costs depending on the predictor's confidence.

## What cleared 98%?

The test uses equal prefixes for the original and recovered models. Each window of 129 tokens gives 128 top-token decisions. The [test harness](tools/probe.py) sampled disjoint offsets in the [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) test split. The first three draws reuse the earlier experiment's input hashes. The fourth excludes all 576 earlier windows. Intervals use 10,000 resamples of complete windows.

| Test sample | Matches | Agreement | 95% interval | Mean KL in nats |
|---|---:|---:|---:|---:|
| [First 64 windows](docs/results/hierarchy/held-out.json) | 8,047 / 8,192 | 98.23% | 97.90–98.55% | 0.002193 |
| [Replication, 256 windows](docs/results/hierarchy/replication.json) | 32,216 / 32,768 | 98.32% | 98.17–98.46% | 0.001741 |
| [Confirmation, 256 windows](docs/results/hierarchy/confirmation.json) | 32,174 / 32,768 | 98.19% | 98.04–98.33% | 0.001886 |
| [Fresh 512 windows](docs/results/hierarchy/fresh.json) | 64,347 / 65,536 | 98.19% | 98.08–98.29% | 0.001796 |
| **Pooled** | **136,784 / 139,264** | **98.22%** | **98.15–98.29%** | |

On the fresh sample, [independent rounding](docs/results/hierarchy/rounding/fresh.json) on the same channel grid achieved 64,083 matches, or 97.78%. Using training activations to compensate for rounding errors added 264 matches, or 0.40 percentage points. This measures a change in how we choose weights. All three storage formats below reproduce the same chosen weights.

On the three shared samples, the [previous archive](NEURON.md) achieved 98.71% and the new one achieved 98.25%. The new archive saves 43,867,886 bytes. In [greedy generation](docs/results/hierarchy/replies.json), **9 of 24** replies matched the full teacher token sequence through the end token, down from 15 with the previous model. Each reply was capped at 256 new tokens. A single different token can change the rest of a reply. The [weight audit](docs/results/hierarchy/recovery.json) found 8.38% of all BF16 values identical to original Qwen and a matrix relative L2 error of 9.56%. The result is specific to this teacher and corpus. The English calibration text may underrepresent rare tokens, code and other languages.

## What prediction saved

Each ZIP was extracted in a clean directory and decoded with the native application. The [three reconstructed checkpoints](docs/results/hierarchy/comparison.csv) matched the target SHA-256 byte for byte. The direct format includes the same calibration and quantization as the other two.

| Format | ZIP bytes | Change from preceding row |
|---|---:|---:|
| Direct entropy coding | 349,124,196 | — |
| Local spiking bit prediction | 347,404,836 | −1,719,360 |
| Local and cross-layer prediction | **347,388,308** | **−16,528** |

The direct format already fits the budget. Hierarchical spiking prediction and the previous layer together saved another **1,735,888 bytes**. The previous layer changed the error count by 136,970 bits and saved 21,762 bytes of entropy-coded data. Extra predictor metadata cost 5,236 bytes. The ZIP headers differ by two bytes. The gain is small compared with the added layer dependency at decode time.

### Where the bits went

The bit predictor visits a binary tree of possible BF16 values for each spatial and precision context. Of 7,903,379,456 potential bit positions across 493,961,216 matrix weights, 4,358,676,753 were implied by the prefix and occupied alphabet. Of the remaining 3,544,702,703 binary choices the model got **68.24%** right. Wrong choices averaged **2.279 per weight**.

| [Decision stage](docs/results/hierarchy/bits-stages.csv) | Binary choices | Wrong predictions | Nodes using previous-layer context |
|---|---:|---:|---:|
| Sign | 493,961,173 | 226,336,780 | 25 |
| Exponent | 1,843,595,883 | 394,998,098 | 483 |
| High three mantissa bits | 954,991,552 | 392,511,510 | 157 |
| Low four mantissa bits | 252,154,095 | 111,882,193 | 8 |

A wrong bit can be repaired by flipping it. The only per-weight payload is the compressed sequence of XOR decisions. The decoder needs to know *where* to flip, so even a correct prediction can cost a fraction of a bit. There are no replacement weight indices or separate original-weight residuals. The archive also needs shared tables of possible values and probabilities.

| Archive component | Bytes |
|---|---:|
| Binary rANS stream, including error locations and terminal states | 345,178,854 |
| Precision tags, point dictionaries and routes, tables, checksums and packet headers | 1,951,116 |
| Trained Tensor Core network | 82,444 |
| Original normalization and bias vectors | 143,104 |
| Layout and seed | 32,290 |
| ZIP container | 500 |
| **Total** | **347,388,308** |

## Implementation

1. [Channel calibration](tools/neuron_calibrate.py) uses 32,768 training positions. This run reused the previous experiment's channel statistics. The [channel plan](tools/neuron_plan.py) uses 0.95 smoothing, a 0.003 embedding floor and quarter-bit tags. The base step is 0.00059.
2. [Quantization](tools/hierarchy_targets.py) uses a [GPTQ](https://arxiv.org/abs/2210.17323)-inspired error feedback update on transformer projections. It estimates input second moments on 65,536 training positions, applies 5% relative diagonal damping, and processes columns by descending input energy in blocks of 128. Each BF16 rounding error updates the remaining columns using a Cholesky factor of the inverse damped matrix. The tied embedding uses independent rounding. The [vector tuning check](docs/results/hierarchy/targets-train.json) selected step zero. The deliverable preserves the original vectors.
3. [Neuron scrambling](src/neuron.cpp) keeps columns aligned and trains the [spiking network](src/network.cu) on sorted chunks of 128 original weights for 8,000 updates with eight ticks. CUDA uses FP16 WMMA with FP32 accumulation. Each matrix learns 16 shared point prototypes. The decoder uses the predicted profile strength, Morton order within precision bands and a leaky integrate-and-fire state per input channel. Spike history resets every 512 rows.
4. The [C++ bit codec](src/bitwise.inl) fits conditional branch probabilities. It reads the previously reconstructed weight at the same row and column of the same projection in the preceding numeric layer. An absolute response of at least three after spatial gain triggers the prior-layer spike. Missing predecessors use the inactive state. A node keeps separate probabilities only if estimated savings exceed the extra 32 bits for its identifier and alternate probability. Each tree also stores a count of these entries. The decoder processes independent packets in parallel, waiting for parent layers before their dependents. Tree traversal and entropy coding run on CPU.
5. The [archive check](tools/bundle.py) extracts only the five files listed in the [manifest](docs/results/hierarchy/bits.verify.json) and compares SHA-256 after recovery. The original Qwen, calibration tensors, training cloud, targets and error overlay are unnecessary for decoding. The executable, CUDA runtime environment, tokenizer and model configuration are separate. Inference tests used the expanded checkpoint in FP32. The ZIP size measures storage and says nothing about peak inference memory.

## Restore the archive

From the project root, use an empty destination and the compiled CUDA application. The output checkpoint is 988,097,824 bytes. These checks use the saved manifest.

```powershell
$check = Get-Content -Raw out/hierarchy/bits.verify.json | ConvertFrom-Json
if ((Get-FileHash out/hierarchy/bits.zip).Hash -ne $check.zip_sha256) { throw 'Archive mismatch' }
Expand-Archive -LiteralPath out/hierarchy/bits.zip -DestinationPath out/restore-bits
.\build\SpikingRenderer.exe recover --dir out/restore-bits --mode bits
if ($LASTEXITCODE) { throw 'Recovery failed' }
if ((Get-FileHash out/restore-bits/bits.safetensors).Hash -ne $check.decoded_sha256) { throw 'Checkpoint mismatch' }
```

## Reproduce the experiment

Follow the [build prerequisites](README.md#build-and-reproduce) and [evaluation setup](DUAL.md#repeat-the-experiment). The [driver](tools/hierarchy_experiment.py) runs the individual stages in a new directory. The recorded stages were run separately and the driver was checked with `--dry-run`. The [audit script](tools/hierarchy_report.py) checks hashes, packet lengths, input windows, error-map totals and agreement.

```powershell
.\build.ps1 -Architecture 120
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
python tools/hierarchy_experiment.py --dir out/hierarchy-repeat
python tools/hierarchy_report.py --dir out/hierarchy
```

To use the native command alone, `hierarchy --controls 1` produces cross-layer, local and direct archives. Supply `--targets` for a prequantized checkpoint with the original header and vectors. Omitting it uses the native rounding path with `--quantum`. The viewer uses the training cloud and the optional map from `recover --mode bits --error-map 1`. The [round-trip test](tests/roundtrip.py) includes out-of-order layers 10 and 9 with deliberately correlated weights, corruption, truncation and source-free recovery.
