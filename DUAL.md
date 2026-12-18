# SpikingRenderer

> This report records a local run. The repository includes measurements and images. Generate the model files under `out/` before using the recovery commands or viewer. See the [setup guide](README.md#quick-start).

[Interactive viewer](ViewPair.cmd) · [All 21 reconstructions](docs/results/dual/comparison.csv) · [Per-window measurements](docs/results/dual/combined.json)

![Learned points for the sorted values on the left and their order on the right](docs/results/dual/comparison.png)

**Both point clouds carry information used to rebuild Qwen.** A 563.85 MB bundle reconstructed a model that matched 8,040 of Qwen's 8,192 next-token choices. Shuffling which chunk owns each pair of points reduced that to 2,232. The unlabelled clouds look the same after this shuffle. Their association with each chunk matters.

**The compression result favors the simpler control.** At 563.69 MB, direct quantization matched 8,069 choices. It led at all five storage budgets tested. The learned points plus original bias and normalization vectors, without matrix corrections, matched zero. These results come from a single [Qwen2.5-0.5B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors), one scramble seed and a limited text sample.

## What survived

[WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) supplied 64 disjoint test windows of 128 predictions each. At each position both models saw the same preceding tokens. Agreement means their highest-probability tokens matched. For comparison with the text itself, the original predicted 3,248 actual tokens correctly, the paired eight-bit model predicted 3,242 and the direct control predicted 3,241. These are separate measurements.

| Mode | Stored MB | Total bits per weight | Agreement before distillation | Agreement after | Matches / 8,192 | Mean KL in nats | Identical BF16 weights | Matrix relative L2 error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Two clouds + 1D vectors | 46.66 | 0.756 | 0.00% | — | 0 | 8.901152 | 0.05% | 98.542% |
| Paired 4 | 316.83 | 5.131 | 69.56% | 72.51% | 5,940 | 0.243531 | 2.83% | 9.193% |
| Direct 4 | 316.67 | 5.128 | 77.95% | 80.13% | 6,564 | 0.117457 | 3.70% | 6.212% |
| Paired 5 | 378.59 | 6.131 | 83.28% | 85.27% | 6,985 | 0.073172 | 4.05% | 4.671% |
| Direct 5 | 378.42 | 6.128 | 88.56% | 90.54% | 7,417 | 0.033957 | 5.78% | 3.155% |
| Paired 6 | 440.34 | 7.131 | 91.27% | 92.27% | 7,559 | 0.019000 | 6.50% | 2.370% |
| Direct 6 | 440.18 | 7.128 | 94.56% | 95.30% | 7,807 | 0.008784 | 9.99% | 1.597% |
| Paired 7 | 502.09 | 8.131 | 95.18% | 96.37% | 7,895 | 0.005123 | 11.43% | 1.196% |
| Direct 7 | 501.93 | 8.128 | 96.98% | 97.40% | 7,979 | 0.002406 | 18.46% | 0.811% |
| Paired 8 | 563.85 | 9.131 | 97.69% | 98.14% | 8,040 | 0.001386 | 21.34% | 0.612% |
| Direct 8 | 563.69 | 9.128 | 98.39% | 98.50% | 8,069 | 0.000798 | 35.41% | 0.438% |

The numeric suffix is the base correction width. Totals include all files needed by the native decoder, in decimal MB before ZIP headers. The last four columns use the distilled checkpoint wherever available. A smaller KL means the full predicted distributions are closer. The direct eight-bit lead was 0.354 percentage points. A [paired bootstrap](tools/report.py) resampling all 64 text windows together within each comparison gave a 95% interval of 0.037 to 0.684 points over 10,000 draws. This only estimates variation across the sampled windows.

The [previous protected model](RESULTS.md) used 725.87 MB and scored 7,754/8,192 (94.65%) on the same windows. Paired 7 saved 223.77 MB and gained 141 matches. The short 990-position experiment is also available [before](docs/results/dual/recovery.json) and [after distillation](docs/results/dual/distilled.json). The two tests use different inputs.

## Can Qwen still write the same answer?

[24 fixed chat prompts](tools/replies.py) included code, explanations, writing, translation and arithmetic. Each model generated greedily from its own previous tokens, stopping at the end-of-message token or 256 tokens. The original finished 23 replies within that limit. All exact matches in this table were completed replies. The [raw outputs and token IDs](docs/results/dual/replies.json) include the capped samples.

| Model | Exact token sequences out of 24 |
|---|---:|
| Paired 7 after distillation | 10 |
| Direct 7 after distillation | 16 |
| Paired 8 before distillation | 16 |
| Paired 8 after distillation | 18 |
| Direct 8 after distillation | 17 |

A single early divergence changes subsequent inputs. This small prompt set illustrates that effect. A matching reply can repeat a mistake by the original model.

## Do the points matter?

[The shuffle test](tools/ablate.py) permuted point assignments within each tensor, moving 3,859,326 of 3,859,631 chunks. It kept the same correction stream, scale, biases, normalization values, header, seed and decoder. The final condition moved both coordinates together so XYZ and UVW stayed paired. The [results](docs/results/dual/pair8-kl-ablation.json) show how much this specific trained decoder depends on the assignments. A decoder trained without points can spend its budget differently, as the direct controls demonstrate.

| Paired 8 after distillation | Matches | Agreement |
|---|---:|---:|
| Original assignments | 8,040 | 98.14% |
| Shuffle XYZ | 4,736 | 57.81% |
| Shuffle UVW | 3,029 | 36.98% |
| Shuffle the pairs | 2,232 | 27.25% |

## How the two networks work

1. [The CUDA encoder](src/data.cu) shuffles indices within each tensor using seed 42, groups values in chunks of 128, and sorts each group in ascending order. An exact inversion check runs before training. The rank map lives on the GPU during encoding and is absent from the saved bundle.
2. [Two spiking autoencoders](src/network.cu) use 128 leaky integrate-and-fire neurons, eight ticks, 1,024 examples per batch and 8,000 Adam updates each. FP16 WMMA matrix products with FP32 accumulation run on Tensor Cores during training and inference. Spike dynamics, sorting, packing and rendering use ordinary CUDA kernels. The displayed points are the actual FP16 bottlenecks. The viewer centers and scales each cloud independently. Colors identify tensor types after training.
3. XYZ on the left learns the sorted values. UVW on the right learns the centered and standardized rank in each pre-sort position. [Validation normalized MSE](docs/results/dual-train.log) fell from 1.00630 to 0.32694 for values and from 1.00967 to 0.97660 for order. Three coordinates preserved little of the scrambled rank sequence.
4. [The joint decoder](src/pair.cu) computes the mean and standard deviation of the predicted sorted values. It adds the mean to the product of the standard deviation and each predicted rank score. Corrections apply in scrambled order before the inverse seeded shuffle.
5. Each chunk stores six FP16 coordinates, one BF16 scale and the two original BF16 weights with largest absolute prediction errors. Two reserved codes mark their positions. The other 126 errors use a scalar codebook learned from normalized errors over 24 Lloyd iterations. Direct controls omit both networks and use a zero predictor. They spend the 96 coordinate bits on one extra bit for each of the first 96 scrambled positions. Per-chunk sizes match. The shared files cost 162,844 bytes more for the paired version.
6. [Distillation](tools/distill.py) tunes only 71,552 bias and normalization parameters. The spiking networks, coordinates, codebooks and recovered matrices stay fixed. Training compares full next-token distributions with the original, using 32,768 WikiText training positions, BF16 rounding in the forward pass and FP32 optimizer state. The best of steps 0, 32, 64, 96 and 128 is selected on 1,024 separate validation positions. The output replaces the original 143,104-byte vector stream. [Evaluation](tools/probe.py) uses FP32 Qwen inference in PyTorch after expanding the whole BF16 checkpoint.

The paired eight-bit payload contains 46,315,572 bytes of coordinates, 494,032,768 bytes of packed codes, 23,157,786 bytes of scales and exceptions, and 342,326 bytes of networks, codebook, 1D parameters, layout and seed. It saves 42.94% of the original 988,097,824-byte file. Loading it expands back to that size. The experiment measures storage and fidelity, with no claim of faster Qwen generation or lower inference memory.

## Open and verify

Run from the project root on Windows with the built CUDA application. [ViewPair.cmd](ViewPair.cmd) opens both clouds. Drag to rotate, scroll to zoom, press Space to pause and Esc to close. Use the existing streams to restore one mode at a time.

```powershell
.\ViewPair.cmd
.\build\SpikingRenderer.exe recover --dir out/dual --mode pair8 --distilled 1
.\build\SpikingRenderer.exe recover --dir out/dual --mode pair7 --distilled 1
.\build\SpikingRenderer.exe recover --dir out/dual --mode flat8 --distilled 1
.\build\SpikingRenderer.exe recover --dir out/dual --mode dual
```

The local output keeps three expanded checkpoints alongside their archives and all 21 sets of recovery inputs. To regenerate other checkpoints, use the matching mode and include `--distilled 1` for the `-kl` suffix. For example, `recover --dir out/dual --mode flat7 --distilled 1` writes `flat7-kl.safetensors`.

The archives below contain only the streams required to restore one checkpoint. They use uncompressed ZIP containers. The executable, Qwen configuration and tokenizer are separate. Each archive was unpacked into a clean directory and decoded there. The SHA-256 matched its corresponding **reconstructed** checkpoint on the tested RTX 5080. The [earlier lossless mode](RESULTS.md) is available for exact recovery of the source.

| Archive | ZIP bytes | SHA-256 records |
|---|---:|---|
| Paired 7 | 502,095,362 | [Verification](docs/results/dual/pair7-kl.verify.json) |
| Paired 8 | 563,849,458 | [Verification](docs/results/dual/pair8-kl.verify.json) |
| Direct 8 | 563,686,210 | [Verification](docs/results/dual/flat8-kl.verify.json) |

```powershell
$check = Get-Content -Raw out/dual/pair8-kl.verify.json | ConvertFrom-Json
if ((Get-FileHash out/dual/pair8-kl.zip).Hash -ne $check.zip_sha256) { throw 'Archive mismatch' }
Expand-Archive -LiteralPath out/dual/pair8-kl.zip -DestinationPath out/restore8
.\build\SpikingRenderer.exe recover --dir out/restore8 --mode pair8 --distilled 1
if ($LASTEXITCODE -ne 0) { throw 'Decode failed' }
if ((Get-FileHash out/restore8/pair8-kl.safetensors).Hash -ne $check.decoded_sha256) { throw 'Decode mismatch' }
```

## Repeat the experiment

Use [the build and Python prerequisites](README.md#build-and-reproduce) and run in a fresh output directory. The full suite keeps 21 expanded checkpoints and needs roughly 32 GB of free disk including temporary files. The native training and decode commands require no Python. Training on the RTX 5080 took 9.78 seconds for the two encoders, all packed streams including controls, and two renders. Subsequent distillation, evaluation and archive checks are additional work.

```powershell
.\build.ps1 -Architecture 120
.\fetch-qwen.ps1
.\tools\fetch-wikitext.ps1
python -m pip install --target build/hf --only-binary=:all: --no-deps pyarrow==26.0.1
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
python tools/experiment.py --dir out/paired-repeat
```

[The driver](tools/experiment.py) accepts `--dry-run` to print the component commands. It includes the earlier protected checkpoint in the text test when available. The saved experiment ran these stages separately and used two probe batches. To rebuild its summary from the existing reports use `python tools/report.py --probes held-out.json held-out-extra.json`. That checks that the sample hashes, teacher predictions and window totals agree.

For a native-only run, start with the following commands. Omit `--controls 1` to skip the direct comparison streams. Avoid mixing files from different runs. The [tests](tests/roundtrip.py) exercise every correction width, both decoders, missing files, corrupted exception markers, vector replacement and the paired renderer with the source removed.

```powershell
.\build\SpikingRenderer.exe pair --dir out/native-repeat --steps 8000 --ticks 8 --seed 42 --controls 1
.\build\SpikingRenderer.exe recover --dir out/native-repeat --mode pair8
.\build\SpikingRenderer.exe view --dir out/native-repeat --compare 1 --color tensor --width 1440 --height 560
ctest --test-dir build --output-on-failure
```
