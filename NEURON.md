# SpikingRenderer

> This report records a local run. The repository includes measurements and images. Generate the model files under `out/` before using the recovery commands or viewer. See the [setup guide](README.md#quick-start).

[Open the viewer](ViewNeuron.cmd) · [Audit the results](docs/results/neuron/summary.json)

**391,256,194 bytes and 98.71% top-token agreement** across 73,728 positions from [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1). The reconstruction used [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors), seed 42 and one RTX 5080. The ZIP is 8.74 decimal MB below the 400 MB limit and saves 60.40% of the original checkpoint storage.

![Learned neuron chunks on the left and the prediction hit rate for each chunk on the right](docs/results/neuron/pulse.png)

The left panel colors the learned 128-weight chunk positions by tensor family. The right displays the same positions by how often the spiking predictor guessed the quantized index. The color scale runs from blue at zero hits to gold at 20% or more, with a square-root mapping and additive blending. One-dimensional vectors have no predicted indices. Neither the visualization cloud nor the hit map is needed for decoding.

## How well did it recover Qwen?

Each model saw identical text prefixes and chose the most probable next token. One comparison covers 128 decisions per window. All windows were disjoint by token offset, with 129 input tokens per window. The first two sets used the earlier experiment's verified sample hashes. The confirmation check used a separate random draw after fixing the archive.

| Sample | Matches | Agreement | 95% interval | Mean KL in nats |
|---|---:|---:|---:|---:|
| [Original 64 windows](docs/results/neuron/held-out.json) | 8,084 / 8,192 | 98.68% | 98.46–98.90% | 0.000936 |
| [Previous 256 windows](docs/results/neuron/replication.json) | 32,352 / 32,768 | 98.73% | 98.61–98.85% | 0.000793 |
| [New 256 windows](docs/results/neuron/confirmation.json) | 32,342 / 32,768 | 98.70% | 98.57–98.83% | 0.000848 |

The intervals resample whole windows 10,000 times, independently for each sample. The [fixed-prompt check](docs/results/neuron/replies.json) produced 15 exactly matching replies out of 24 with greedy generation capped at 256 new tokens. All 15 reached the end token. The [weight audit](docs/results/neuron/recovery.json) found 13.57% of BF16 values identical and 5.46% relative L2 error on matrices. Top-token agreement measures agreement with this teacher, including its mistakes. Calibration and testing used separate splits from one English corpus. Precision allocated by token frequency may affect rare tokens, code and other languages differently.

## How much did prediction contribute?

The [four formats](docs/results/neuron/comparison.csv) encode exactly the same quantized checkpoint. All four restored in clean directories with identical SHA-256 digests. Test logs that use the name `neuron-kl` therefore apply to `pulse-kl` too. The third text sample was run directly on `pulse-kl`.

| Format | ZIP bytes | Index hits | How it reconstructs the weights |
|---|---:|---:|---|
| Direct | 392,532,352 | — | Code all indices using their scale and precision classes. |
| Individual points | 395,395,192 | 5.45% | Use one FP16 point per output neuron and the previous signed spike. |
| Shared points, history off | 391,615,388 | 5.16% | Use 16 prototypes per matrix with a spatial readout only. |
| Shared points, learned history | **391,256,194** | **5.16%** | Use spatial features and the recent firing rate with gains trained per group. |

The calibrated direct method already reached the size target. Sharing points and using spike history saved a further **1,276,158 bytes** over that method. Against the identical shared geometry with history disabled, the saving was **359,194 bytes**. The individual point model got the most indices right but cost more overall. Learning the probability distribution of the misses matters along with top-1 prediction.

Of 493,961,216 matrix weights the final predictor reproduced 25,497,977 indices directly. The other **468,463,239** needed exceptions. A correct prediction has no index in the exception alphabet. Every lane still needs a binary hit or miss decision encoded into a compressed flag stream.

| Final archive component | Bytes |
|---|---:|
| Exception indices | 374,728,539 |
| Hit and miss flags | 14,081,333 |
| Routes, model, vectors, entropy tables, checksums, seed and layout | 2,445,818 |
| Uncompressed ZIP container overhead | 504 |
| **Total** | **391,256,194** |

## What the encoder and decoder do

1. [Channel calibration](tools/neuron_calibrate.py) estimates mean squared gradients along both axes of every matrix using 32,768 training predictions. The [precision plan](tools/neuron_plan.py) smooths the estimates and mixes in training token frequency and teacher probability mass for the tied embedding. A quarter-bit precision class is stored per row and input column. The quantizer scales its base step of 0.00036 by 2 to the power of minus one quarter of the combined class, then rounds to BF16.
2. [The native codec](src/neuron.cpp) shuffles entire output neurons with a seeded permutation. Matrices of equal input width share a seeded input permutation across every row, keeping channels aligned. [CUDA](src/data.cu) sorts chunks of 128 within those rows. The [spiking network](src/network.cu) trains for 8,000 updates using eight ticks and FP16 Tensor Core products with FP32 accumulation. The resulting points are averaged per neuron.
3. Each matrix learns a dictionary of 16 points from those neuron positions using 12 Lloyd iterations. Four bits per neuron choose a prototype. The decoder reconstructs the same Morton ordering within each precision band, using the seeded shuffle to break ties. Proximity along this spatial order approximates neighboring points. There is no exhaustive nearest-neighbor search.
4. The Tensor Core decoder predicts the rank profile of each prototype. Its RMS sets the input gain for a signed leaky integrate-and-fire neuron per aligned input channel. Each channel consumes the previously reconstructed weight and updates its firing rate. State starts fresh every 512 output rows. A fitted categorical readout predicts the most frequent quantized index for each precision, scale and spike context.
5. The encoder chooses among five firing-history gains per scale and precision group by estimated rANS cost, including symbol metadata. Nonzero gains cover 94.53% of matrix weights. It saves the gains, distributions, flags and only the incorrect indices. Traversal, spike state and entropy coding use native CPU threads. The decoder checks packet counts, hashes and rANS terminal states.
6. [Distillation](tools/distill.py) adjusts only bias and normalization values using 32,768 training positions. Validation on 1,024 positions selected step 96 out of 128. All formats share the same 143,104-byte vector data. The [evaluation harness](tools/probe.py) runs the expanded Qwen checkpoint in FP32 on CUDA.

## Restore and reproduce

Run these commands from the project root with the native application built. Restoring the ZIP needs just its five files and the CUDA executable. The output expands to 988,097,824 bytes. The configuration and tokenizer are separate. The storage result does not imply lower memory consumption during Qwen generation.

```powershell
$check = Get-Content -Raw out/neuron/pulse-kl.verify.json | ConvertFrom-Json
if ((Get-FileHash out/neuron/pulse-kl.zip).Hash -ne $check.zip_sha256) { throw 'Archive mismatch' }
Expand-Archive -LiteralPath out/neuron/pulse-kl.zip -DestinationPath out/restore-pulse
.\build\SpikingRenderer.exe recover --dir out/restore-pulse --mode pulse --distilled 1
if ($LASTEXITCODE) { throw 'Recovery failed' }
if ((Get-FileHash out/restore-pulse/pulse-kl.safetensors).Hash -ne $check.decoded_sha256) { throw 'Checkpoint mismatch' }
```

To repeat training, follow the [build prerequisites](README.md#build-and-reproduce) and [evaluation setup](DUAL.md#repeat-the-experiment). Use a fresh directory with about 12 GB free. The [repeat driver](tools/neuron_experiment.py) runs the individual stages used here. Use `--dry-run` to inspect the commands. The driver was checked in dry-run mode, and the stages were executed separately.

```powershell
.\build.ps1 -Architecture 120
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
python tools/neuron_experiment.py --dir out/neuron-repeat
```

The command `SpikingRenderer.exe neuron` uses the calibration file `plan.bin` in the given directory when present. Without it the application uses equal precision. Training requires 2D matrix widths divisible by 128. Use `--controls 1` to include the direct and history-disabled variants. Run `python tools/neuron_report.py` to audit saved sizes, hashes, hit counts and bootstrap intervals. The [native tests](tests/roundtrip.py) exercise decoding after removing the source, channel plan, cloud and hit map, malformed files, incorrect modes, vector replacement and the independent quantization reference.
