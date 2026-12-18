# SpikingRenderer

[Results and intervals](docs/results/rate/summary.json) · [Training trace](docs/results/rate/learning.csv) · [Neuron assignments by matrix](docs/results/rate/matches.csv) · [Viewer](ViewRate.cmd)

**No tested checkpoint met both targets.** The smaller ZIP was 1,410,876 bytes under the 300 MB limit and missed 98% agreement by 0.82 percentage points. The higher-precision ZIP met the agreement target across all five samples and used 39,034,693 bytes over the limit.

| Configuration | ZIP bytes | Bits per parameter | Top-token matches | Agreement | 95% interval | Identical replies |
|---|---:|---:|---:|---:|---:|---:|
| [Smaller archive](docs/results/rate/rate.verify.json) | 298,589,124 | 4.835 | 167,178 / 172,032 | 97.18% | 97.10–97.26% | [4 / 24](docs/results/rate/replies.json) |
| [Higher precision](docs/results/rate/quality/rate.verify.json) | 339,034,693 | 5.490 | 168,743 / 172,032 | 98.09% | 98.02–98.16% | [10 / 24](docs/results/rate/quality/replies.json) |

The results compare the highest-probability next token with [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors) given identical prefixes. They measure agreement with a teacher, including its mistakes. The reply test lets each model generate its own continuation greedily for up to 256 new tokens and checks for an identical sequence through the stop token. All sizes include the stored ZIP container, network, routes, probability tables, vectors, checksums, layout and seed. Software, tokenizer and model configuration are separate. Recovery expands the model into a 988,097,824-byte BF16 checkpoint before inference.

![Learned weight chunks on the left and corrections per weight on the right](docs/results/rate/rate.png)

The left panel shows the spatial representation learned from scrambled, sorted weights, colored by tensor family. The right panel shows how often the decoder had to flip a predicted bit on each 128-weight chunk. Blue means at most one correction per weight and gold means at least 3.75. The error map and cloud are only needed for the viewer.

## What changed the size?

All five controls in this table reproduce **identical checkpoint bytes**. The [audit](tools/rate_report.py) verifies SHA-256 against the target, and the [packager](tools/bundle.py) checks recovery in a clean directory. The first comparison uses a direct entropy coder on exactly the same quantization grid.

| Format | ZIP bytes | Change from previous row |
|---|---:|---:|
| [Direct coding](docs/results/rate/direct.verify.json) | 300,440,382 | |
| [Previous hierarchical predictor](docs/results/rate/baseline/bits.verify.json) | 298,779,973 | −1,660,409 |
| [Tensor Core network with estimated bit loss](docs/results/rate/bits.verify.json) | 298,781,743 | +1,770 |
| [Spiking dynamics fitted on actual compressed bytes](docs/results/rate/tuned.verify.json) | 298,599,781 | −181,962 |
| [Learned cross-layer matches enabled](docs/results/rate/rate.verify.json) | **298,589,124** | **−10,657** |

Together, byte training and matching saved 190,849 bytes over the previous codec after accounting for the small regression from the estimated loss. Reaching 298.59 MB involved substantially coarser quantization than the [347.39 MB experiment](HIERARCHY.md). The lossless entropy coding changes leave the selected BF16 targets intact. The quantizer sets the main trade-off between storage and fidelity.

### Training and matching

1. [Margin calibration](tools/rate_calibrate.py) measures sensitivity of the gap between the two leading teacher logits over 131,072 training positions. The [smaller build](tools/rate_targets.py) blends this with empirical Fisher estimates, uses a base step of 0.00094 and compensates for rounding with training activation moments. The explicit sparse embedding cutoff was disabled in the final run. The [higher-precision build](docs/results/rate/quality/targets.json) uses the earlier Fisher plan with a 0.000632 step, 0.002 embedding floor and 0.032 relative damping. Both builds use 131,072 training positions for the activation moments. The original bias and normalization vectors are preserved.
2. [CUDA training](src/network.cu) adds a differentiable Gaussian code-length estimate to the rank and spatial objectives. Its gradient flows through the decoded RMS, learned coordinates and spiking encoder for 8,000 updates. This proxy alone increased the archive size slightly.
3. [Native byte optimization](src/bitwise.inl) runs 11 complete entropy encodes. Coordinate descent varies membrane leak, firing-rate update, readout cutoff, spike threshold and activity center. Each trial refits the binary probability trees and compares actual rANS lengths plus serialized metadata. Other archive members have fixed sizes during this search. The search lowered the smaller model's native stream from 298,523,425 to 298,341,441 bytes before matching.
4. [Matching](src/rate.inl) uses Tensor Core products between bipolar sign vectors to search all output rows of the same projection in the preceding numeric layer. Each row may choose its own predecessor, including an anticorrelated one. The encoder fits the probability that the signs agree and retains a route only when the estimated sign code saves more than the five bytes needed for its two addresses and confidence. Each matrix adds a two-byte count. Of 4,287 retained links, 4,275 used a different row index. The table used 21,773 bytes. The compressed corrections shrank by 32,428 bytes. The two ZIP names differ by two bytes.
5. The decoder reads earlier layers before their dependents, uses the learned match for the sign bit, and retains the earlier aligned spike context and hierarchical XOR coding for the remaining bits. The [synthetic test](tests/roundtrip.py) recovers all 2,048 deliberately shifted and sign-inverted rows with the source and cloud absent. It also tests a truncated stream and a mismatched mode.

### Behavioral checks

Each sample contains disjoint windows from the [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) test split. The first 1,088 windows match the earlier experiment. The last 256 exclude those offsets. The intervals resample complete windows 10,000 times. This English text benchmark gives limited evidence about code, multilingual text and rare tokens.

| Windows | Positions | Smaller | Higher precision |
|---|---:|---:|---:|
| [First 64](docs/results/rate/legacy.json) | 8,192 | 97.51% | 98.05% |
| Replication, 256 | 32,768 | 97.27% | 98.14% |
| Confirmation, 256 | 32,768 | 97.16% | 98.09% |
| [Previous 512](docs/results/rate/fresh.json) | 65,536 | 97.11% | [98.05%](docs/results/rate/quality/fresh.json) |
| [New 256](docs/results/rate/reserved.json) | 32,768 | 97.16% | [98.13%](docs/results/rate/quality/reserved.json) |

On the earlier 139,264 positions, the 339.03 MB build had 98.08% agreement versus 98.22% for the 347.39 MB build. It saved 8,353,615 bytes. A separate [bias and normalization tuning run](docs/results/rate/rate-train.json) lowered validation KL slightly but reduced pooled top-token agreement on the smaller model to 97.07%. The results above use the unmodified vectors.

## Run locally

Follow the [quick start](README.md#quick-start) for the native build, Qwen and WikiText downloads and Python dependencies. The repository includes result snapshots. Generate model files locally in a fresh directory. The driver was checked in dry-run mode, and the stages were executed separately. This run reused the earlier training-split channel statistics. The driver regenerates them.

```powershell
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
python tools/rate_experiment.py --dir out/rate
python tools/rate_report.py --dir out/rate
.\ViewRate.cmd
```

To restore only one existing archive, use its matching verification file. The higher-precision files are under `out/rate/quality`.

```powershell
$run = 'out/rate'
$check = Get-Content -Raw "$run/rate.verify.json" | ConvertFrom-Json
if ((Get-FileHash "$run/rate.zip").Hash -ne $check.zip_sha256) { throw 'Archive mismatch' }
Expand-Archive -LiteralPath "$run/rate.zip" -DestinationPath out/restore-rate
.\build\SpikingRenderer.exe recover --dir out/restore-rate --mode rate
if ($LASTEXITCODE) { throw 'Recovery failed' }
if ((Get-FileHash out/restore-rate/rate.safetensors).Hash -ne $check.decoded_sha256) { throw 'Checkpoint mismatch' }
```
