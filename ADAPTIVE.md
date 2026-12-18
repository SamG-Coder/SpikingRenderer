# SpikingRenderer

> This report records a local run. The repository includes measurements and images. Generate the model files under `out/` before using the recovery commands or viewer. See the [setup guide](README.md#quick-start).

[Open the adaptive viewer](ViewAdaptive.cmd) · [Measurements](docs/results/adaptive/comparison.csv) · [Native implementation](src/spatial.cpp)

![Left, original learned chunk positions by tensor type. Right, the same positions by index cost with bright markers for the shared points.](docs/results/adaptive/spatial8.png)

## What changed

The 499.05 MB spatial reconstruction matched Qwen on 32,319 of 32,768 next-token decisions. The [earlier 563.69 MB direct quantizer](DUAL.md) matched 32,261. This saves **64.64 MB** while matching 58 more decisions. A new 499.51 MB scalar quantizer matched 32,363 and produced a closer probability distribution. We beat the earlier benchmark. The experiment does not establish that 3D grouping adds an advantage over a well-calibrated scalar quantizer.

The renderer on the left shows the encoder's chunk points after training, colored by tensor family. The right panel marks the actual 255 FP16 centroids stored in `spatial8.asd`. Blue regions use fewer index bits per weight, gold regions use more. Colors are relative to the selected budget. The camera clips some distant outliers. The viewer also needs `xyz.fp16` to show the original cloud. Its 23.16 MB is excluded from recovery because the decoder works without that file.

## Independent checks

We used the same [Qwen2.5-0.5B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors) and [WikiText-2 raw data](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) as before. The first check used the original 64 test windows with a matching input hash. The second used 256 fresh windows, with all 129 token positions in each window disjoint from both the original sample and each other. It excluded overlapping offsets before sampling with seed 7401. These samples are from one corpus and one checkpoint.

| Reconstruction | Stored MB | Bits per weight | First 8,192 | Fresh 32,768 | Fresh KL in nats | Identical BF16 | Identical generations / 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous paired 8 | 563.85 | 9.131 | 98.14% | 97.97% | 0.001329 | 21.34% | 18 |
| Previous direct 8 | 563.69 | 9.128 | 98.50% | 98.45% | 0.000761 | 35.41% | 17 |
| Spatial 7 | 437.08 | 7.078 | 97.74% | 97.15% | 0.001901 | 14.87% | 13 |
| Scalar 7 | 437.80 | 7.089 | 97.57% | 97.60% | 0.001584 | 16.21% | 13 |
| Spatial 8 | 499.05 | 8.081 | 98.78% | 98.63% | 0.000474 | 29.58% | 19 |
| Scalar 8 | 499.51 | 8.089 | 98.79% | 98.76% | 0.000405 | 30.40% | 16 |
| Spatial 9 | 560.82 | 9.082 | 99.51% | 99.43% | 0.000087 | 52.19% | 22 |
| Scalar 9 | 561.18 | 9.087 | 99.51% | 99.49% | 0.000077 | 53.29% | 20 |

The two percentage columns compare top choices given identical prefixes. On the larger sample Qwen predicted 12,862 true tokens correctly, Spatial 8 predicted 12,850 and Spatial 9 predicted 12,860. A smaller KL indicates closer probability distributions. The [generation test](docs/results/adaptive/replies.json) used each model's own greedy tokens on 24 fixed chat prompts, capped at 256 new tokens. Of Spatial 9's 22 identical sequences, 21 ended naturally and one matched through the cap. This small prompt set is illustrative.

The [paired bootstrap](docs/results/adaptive/intervals.json) draws 256 whole text windows with replacement 10,000 times. The Spatial 8 lead over the previous direct quantizer was 0.177 percentage points, with an exploratory 95% interval of +0.009 to +0.339. Relative to Scalar 8 it was −0.134 points, with an interval of −0.293 to +0.024. The smaller budget result also reversed between samples. These intervals only describe variation over the sampled windows and have no multiple-comparison adjustment.

[Original test](docs/results/adaptive/held-out.json) · [Fresh windows and scores](docs/results/adaptive/replication.json) · [Weight audit](docs/results/adaptive/recovery.json) · [All cell rates](docs/results/adaptive/spatial8-cells.csv)

## How the representation works

1. The native program scrambles within each tensor using seed 42, sorts chunks of 128 and checks exact inversion before learning. The [spiking autoencoder](src/network.cu) runs 8,000 updates with eight ticks, 128 leaky integrate-and-fire neurons and FP16 WMMA matrix products with FP32 accumulation on the RTX 5080. Its normalized validation error fell from 1.00630 to 0.32694. No target scene supplies positions.
2. [Teacher calibration](tools/sensitivity.py) uses 8,192 training positions, sampling from the original next-token distributions. Mean squared log-probability gradients estimate a diagonal Fisher sensitivity for each of the 169 matrices. This is a local proxy for the effect of weight errors. For models without `fisher.json` the encoder uses equal sensitivity.
3. The [adaptive tree](src/spatial.cpp) begins with one shared point per log-sensitivity band. It repeatedly splits the region with the greatest sensitivity-weighted variance along its most variable axis. It stops when no eligible split remains or at the one-byte routing limit of 255 cells. This is a post-training partition of the spiking coordinates. A chunk references one shared point. Regions can share or subdivide their points. The tree does not grow additional neurons during backpropagation.
4. Of 3,859,631 chunks, 559 are one-dimensional vectors kept separately. The remaining 3,859,072 matrix chunks use 255 shared points with 66 to 103,618 chunks per cell. Of those points, 229 cover more than one transformer layer. The partition is based on coordinates and sensitivity, with no layer adjacency rule.
5. Each centroid passes through the shared Tensor Core decoder. Its 128 predicted ranks define knots between the observed minimum and maximum in that cell. Interpolating the knots and snapping to BF16 gives candidate weight values. The allocator compares 65 spacings per cell and trades Fisher-weighted error against estimated entropy plus metadata. The scalar control uses the same search and entropy coder on a uniform grid between each matrix's endpoints, independently of the spiking network. It needs neither points nor routes.
6. The temporary sort map places the chosen indices into scrambled lane order. Independent byte-oriented rANS streams encode the indices on CPU threads. At recovery the decoder regenerates each grid, checks its fingerprint, decodes the indices and inverts the scramble in CUDA. Floating-point changes on another GPU or toolchain may fail the grid check. The file expands to 988,097,824 bytes for Qwen inference. This is a storage experiment.
7. [Bias and normalization distillation](tools/distill.py) used 32,768 training positions with separate validation on 1,024 positions. The validation minimum selected step 128 only for the two 7-bit targets. The 8- and 9-bit models retain the original 1D stream. [A separate decoder experiment](tools/spatial_head.py) trained a shared 3 → 32 → 2 network on 16,384 training positions. It predicts an affine adjustment from each centroid and learns by differentiating the teacher KL through the recovered matrices with straight-through BF16 rounding. [Validation](docs/results/adaptive/spatial7-kl-head.json) selected the identity at step zero. Native recovery confirmed the identity head preserved the checkpoint hash. No head data are included in the reported sizes.

## Where the bytes go

The previous paired 8 scheme used 494,032,768 bytes of correction codes, 23,157,786 bytes of scales and exceptions, and a 2,044-byte codebook. Spatial 8 removes those streams along with the separate order network. It still stores a choice for **every matrix weight**. A bare point cloud cannot recover this model.

| Spatial 8 component | Bytes |
|---|---:|
| Entropy-coded per-weight indices | 493,887,210 |
| One route byte per chunk | 3,859,631 |
| Active grid indices and frequencies | 1,033,152 |
| File and cell headers including 255 XYZ points | 8,690 |
| Shared spiking network | 82,444 |
| Bias and normalization vectors | 143,104 |
| Original layout and seed | 32,290 |
| **Total before ZIP wrapper** | **499,046,521** |

The indices alone are 98.97% of the payload. They cost 23.31 MB less than the previous paired 8 correction data. Spatial 9 spends 555.42 MB on indices, which exceeds the previous correction budget. Spatial 8 is the option that meets both goals relative to the previous high-fidelity model. The trained coordinates do useful work in constructing the grids, but the stronger scalar control shows what can be achieved without them.

## Restore a checkpoint

Use the existing output from the project root. These commands require the CUDA build. The expanded checkpoint is written in the selected directory and replaces an older restore of the same mode.

```powershell
.\ViewAdaptive.cmd
.\build\SpikingRenderer.exe recover --dir out/adaptive --mode spatial8
.\build\SpikingRenderer.exe recover --dir out/adaptive --mode spatial9
.\build\SpikingRenderer.exe recover --dir out/adaptive --mode spatial7 --distilled 1
.\build\SpikingRenderer.exe recover --dir out/adaptive --mode scalar8
```

Each archive contains just the files required for its mode. The native executable, tokenizer and model configuration are separate. Every archive was unpacked in isolation and reproduced the benchmarked reconstruction byte-for-byte.

| Mode | ZIP archive | Verification hashes |
|---|---|---|
| Spatial 7 with tuned vectors | 437.09 MB | [SHA-256](docs/results/adaptive/spatial7-kl.verify.json) |
| Spatial 8 | 499.05 MB | [SHA-256](docs/results/adaptive/spatial8.verify.json) |
| Spatial 9 | 560.82 MB | [SHA-256](docs/results/adaptive/spatial9.verify.json) |
| Scalar 8 | 499.51 MB | [SHA-256](docs/results/adaptive/scalar8.verify.json) |
| Scalar 9 | 561.18 MB | [SHA-256](docs/results/adaptive/scalar9.verify.json) |

```powershell
Expand-Archive -LiteralPath out/adaptive/spatial8.zip -DestinationPath out/restore-spatial8
.\build\SpikingRenderer.exe recover --dir out/restore-spatial8 --mode spatial8
if ($LASTEXITCODE) { throw 'Decode failed' }
$check = Get-Content -Raw out/adaptive/spatial8.verify.json | ConvertFrom-Json
if ((Get-FileHash out/restore-spatial8/spatial8.safetensors).Hash -ne $check.decoded_sha256) { throw 'Hash mismatch' }
```

## Reproduce the run

Use the [project build and evaluation prerequisites](README.md#build-and-reproduce) plus the [paired experiment prerequisites](DUAL.md#repeat-the-experiment). The repeat driver reads the previous reference files in `out/dual` and creates a new directory. Budget around 24 GB of free disk for a complete repeat. The measured run used the same component commands individually. The [driver](tools/adaptive_experiment.py) also supports `--dry-run` to print them.

```powershell
.\build.ps1 -Architecture 120
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
python tools/adaptive_experiment.py --dir out/adaptive-repeat
```

To train just the native codec with teacher calibration, use a fresh directory and run the following.

```powershell
python tools/sensitivity.py --dir out/native-spatial
.\build\SpikingRenderer.exe adaptive --dir out/native-spatial --controls 1
.\build\SpikingRenderer.exe recover --dir out/native-spatial --mode spatial8
.\build\SpikingRenderer.exe view --dir out/native-spatial --allocation spatial8 --color tensor --width 1500 --height 600
ctest --test-dir build --output-on-failure
```

[Automated tests](tests/roundtrip.py) cover synthetic recovery after source and full cloud removal, both methods across three rates, damaged streams, missing network, cell IDs, identity and nonidentity heads, and rendering. A fresh native training and encoding pass with the saved calibration reproduced the hashes of all six ASD streams, network, cloud, vectors, seed and layout.
