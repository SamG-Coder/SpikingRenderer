# SpikingRenderer

SpikingRenderer is a C++ and CUDA experiment in compressing Qwen weights with spiking neural networks. NVIDIA Tensor Cores train a 3D representation of sorted weight chunks. The renderer shows the learned points, and the hierarchical decoder uses shared prototypes derived from those points to predict individual bits.

[Quick start](#quick-start) · [Benchmark report](HIERARCHY.md) · [MIT license](LICENSE)

## Context-conditioned spiking renderer

[Experiment and controls](DYNAMIC.md) · [32B replay](docs/results/dynamic/32/context.mp4) · [14B replay](docs/results/dynamic/14/context.mp4) · [14B results](docs/results/dynamic/14/results.json) · [32B results](docs/results/dynamic/32/results.json)

**The new renderer recovered about as many matches as it lost.** It uses current activations to mix nearby channels, rejects stale spike history and reranks the frozen 0.5B child’s top 16 tokens. Each row compares the same 172,032 WikiText-2 decisions against the matching Qwen2.5-Instruct donor.

| Donor | Original agreement | Dynamic agreement | Gained / lost | Net matches | 95% interval for change, percentage points |
|---|---:|---:|---:|---:|---:|
| 14B | 60.2748% | 60.2737% | 633 / 635 | −2 | −0.0413 to +0.0401 |
| 32B | 58.6158% | 58.6280% | 364 / 343 | +21 | −0.0180 to +0.0424 |

**Keep the original child for now.** Both intervals include zero. The new ZIP adds 26,630 bytes for a total of 300,017,758 bytes. Scoring four 128-token windows took about 32 ms instead of 27 ms on the RTX 5080.

The donor’s pick appeared in the shortlist on **91.85%** of 14B decisions and **90.63%** of 32B decisions. Even perfect reranking would miss the 98% target. The measured donor ranks suggest testing 256 candidates next. At that width the donor’s choice would be available on 98.32% and 98.02% of decisions, respectively. The harder problem is identifying it.

After [building on Windows](#build-and-reproduce), run `.\ViewContext.cmd` to step through the 32B replay. Use **Space** to pause and **Left / Right** to step. Token 49 gains a match and token 121 loses one. Run `.\ViewContext.cmd --dir docs/results/dynamic/14` for 14B. Both captures work without model weights.

![The 32B child at token 49. Signed spikes appear on the left and rejected history on the right.](docs/results/dynamic/32/context.png)

## Learning from persistent errors

[Training study](HISTORY.md) · [Test comparisons](docs/results/history/comparison.svg) · [14B measurements](docs/results/history/14.json) · [32B measurements](docs/results/history/32.json)

We trained two sets of six Qwen2.5-0.5B continuations using error history, gradient-based 3D grouping and adaptive splits. All twelve learned more of their donor’s choices on repeated text and lost matches on the test set. Each archive stayed at 299,991,128 bytes. With weights frozen, the learned groups lost most of their advantage on different input windows.

Open `ViewDebug.cmd --debug transfer --atlas 1` to compare familiar and separate windows. Keys **6**, **7** and **8** show gradient history, adaptive splitting and transfer.

## Debugging donor transfer in the renderer

[Walkthrough and controls](DEBUG.md) · [Open the viewer](ViewDebug.cmd) · [Where predictions change](docs/results/debug/margins.svg)

After building on Windows, launch `ViewDebug.cmd` to inspect the captured Qwen2.5-32B to 0.5B run. The two bundled captures work without the model weights. Press **Space** to pause the flow and **[** or **]** to step through nine measured model states. Press **1–4** to compare update size, recovered and lost choices, conflicting influences, and learning rate. Press **5** to return to the flow. Press **A** for the block atlas. Use `ViewDebug.cmd --dir docs/results/debug/14` to switch donors.

[32B flow video](docs/results/debug/32/flow.mp4) · [14B flow video](docs/results/debug/14/flow.mp4) · [How to read the flow](DEBUG.md#follow-the-flow)

![Channel speed, local motion cancellation and measured agreement during a weight sweep](docs/results/debug/32/flow.png)

Widening the correction roughly doubled median output-row movement. The 32B-trained child gained 3,796 donor matches and lost 3,864. On 67,398 of 172,032 positions neither version chose the donor’s token. The [replays and retraining study](DEBUG.md) separate the effects of channel selection, correction strength and learning rate.

## Teaching a 0.5B child with 14B and 32B donors

[Donor study and reproduction](DONORS.md) · [Comparison chart](docs/results/donors/comparison.svg) · [All child blocks](docs/results/donors/blocks.svg) · [Results and paired intervals](docs/results/donors/scores.json)

The full Qwen2.5-14B-Instruct and 32B-Instruct donors ran one transformer block at a time on a 16 GB GPU. Training the same 0.5B spiking child with 32B raised agreement with that donor from **54.91% to 58.62%**. The 14B-trained child matched 60.27% of its own donor's choices. Pairing each child with its own donor added 1,815 matches on the prefixes where the donors disagreed. Neither child reached 98%.

On 172,032 WikiText-2 test decisions, next-token accuracy reached 41.40% with 14B, 41.92% with 32B, 43.13% with equal parts 32B and text, and **43.54% with text alone**. These children each occupy 299,991,128 bytes as ZIPs. At the original learning rate, expanding generated corrections to 345,407,576 bytes did not improve accuracy or agreement with either donor.

## Compressing the 1.5B parent directly

[Direct compression study](PARENT.md) · [Comparison chart](docs/results/parent/comparison.svg) · [Measurements](docs/results/parent/scores.json) · [Independent recount](docs/results/parent/audit.json)

The 299,999,934-byte reconstruction of Qwen2.5-1.5B-Instruct with spike-generated corrections matched **45.699%** of the original parent's next-token choices. Conventional vector quantization alone reached 0.185% in this setup. Tuning its biases and normalization values reached 31.069%. A matched control storing low-rank corrections reached 45.795%, with no clear advantage for either correction method. All compressed 1.5B variants failed to finish any of the 24 chat prompts. The earlier 0.5B student remains closer to the parent under 300 MB.

A [follow-up with layer-by-layer calibration](LAYERS.md) raised agreement to **48.214%** at the same archive size. Reallocating precision alone reduced agreement. Fitting existing scale values to the original block outputs accounted for the improvement. The stored control reached 48.157% and both models still failed the chat termination check.

## Generating corrections from spikes

[Experiment and recovery instructions](GENERATOR.md) · [Budget comparison](docs/results/generator/budget.svg) · [Scores](docs/results/generator/scores.json) · [Chat marker results](docs/results/generator/chat.json)

A spiking encoder and 15.14 MB of trained readout weights generated corrections for 72 matrices. The 0.5B student matched **68.66%** of the unmodified Qwen2.5-1.5B-Instruct parent's 172,032 test choices, up from 68.05% in the previous experiment. Stored corrections reached 68.76% at the same 640 training steps. The spiking model remains 29.34 percentage points short of 98%. Preserving the two chat markers raised completed replies from 7 to 23 out of 24 at 299,991,128 bytes. Five replies matched the parent exactly.

## Training across Qwen sizes

[Family experiment](FAMILY.md) · [Scores and paired intervals](docs/results/family/scores.json) · [Two-model archive checks](docs/results/family/pairs.json)

A 299,960,223-byte 0.5B student trained on the 1.5B parent with low-rank updates agreed with that parent on 68.05% of the 172,032 test positions. It predicted 40.40% of actual next tokens correctly, up from 39.28% before training. Agreement with the original 0.5B model fell from 97.18% to 86.14%. Fewer replies finished within the token limit. A separate storage experiment shared one spiking network trained on rows from four Qwen sizes and saved 102,861 bytes across two complete quantized models.

## Transferring from Qwen2.5-1.5B-Instruct

[Parent and standalone controls](TRANSFER.md) · [Measurements](docs/results/transfer/results.json) · [Combined archive manifest](docs/results/transfer/donor/rate-kl.verify.json)

A frozen spiking network trained on the 1.5B model saved 5,847 bytes when compressing the same 0.5B checkpoint. Separately, using the 1.5B model as teacher improved the quantized student's agreement with that parent from 65.72% to 66.37% and actual next-token accuracy from 39.28% to 39.48%. Fewer greedy replies finished within the generation limit. The combined archive took 298,583,277 bytes.

## Learned neuron matching and compressed size

[Experiment report](RATE.md) · [Measurements](docs/results/rate/summary.json) · [Rate viewer](ViewRate.cmd)

The native encoder trains spiking dynamics by measuring complete compressed streams. It learns which neurons in the previous layer help predict weight signs and charges the storage cost of each match. On 172,032 held-out next-token predictions, the 298.59 MB archive matched Qwen 97.18% of the time. A higher-precision version reached 98.09% at 339.03 MB. Neither run met both targets together.

## Hierarchical and cross-layer bit prediction

[Open the viewer](ViewHierarchy.cmd) · [Watch the orbit](docs/results/hierarchy/orbit.mp4) · [Results and recovery instructions](HIERARCHY.md) · [Archive manifest](docs/results/hierarchy/bits.verify.json)

The spiking model predicts each matrix weight from its sign through its finest mantissa bits. It uses nearby points and the same projection in the preceding transformer layer. A compressed XOR stream identifies the bits to flip. The complete archive matched 136,784 of 139,264 Qwen next-token choices across four disjoint test samples (98.22%). Nine of 24 greedy replies matched exactly. The same weights took 349.12 MB with direct encoding.

![Learned neuron chunks at left and wrong bits per weight at right](docs/results/hierarchy/bits.png)

## Quick start

On Windows, install the Visual Studio C++ build tools, CMake, Ninja and the CUDA Toolkit. The [tested configuration](#build-and-reproduce) uses an RTX 5080. Build and run the synthetic tests without downloading Qwen.

```powershell
git clone https://github.com/SamG-Coder/SpikingRenderer.git
Set-Location SpikingRenderer
.\build.ps1
```

To train and view a first cloud, fetch the pinned Qwen files and run the native trainer. Drag to orbit, scroll to zoom and press Space to pause.

```powershell
.\fetch-qwen.ps1
.\build\SpikingRenderer.exe train --dir out/learned --color tensor
.\View.cmd
```

For the **347.39 MB experiment**, start with a Python environment containing CUDA PyTorch, then run the following from the project root. The driver creates a new output directory and generates the calibration data, archives, checkpoints, viewer data and evaluation reports. Allow several GB of free disk space.

```powershell
.\tools\fetch-wikitext.ps1
python -m pip install --target build/hf --only-binary=:all: transformers==4.57.3 safetensors==0.8.0 pyarrow==26.0.1
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
python tools/hierarchy_experiment.py --dir out/hierarchy
.\ViewHierarchy.cmd
```

The [recorded results](docs/results/) include images, measurements and archive hashes. Model weights, datasets and builds stay local. The debug launcher uses the bundled row captures. Other viewer launchers and recovery commands use the corresponding experiment's generated files under `out/`. [Recovery instructions](HIERARCHY.md#restore-the-archive) explain how to verify a generated archive.

## License

SpikingRenderer's code and documentation use the [MIT License](LICENSE). The download scripts fetch [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [WikiText](https://huggingface.co/datasets/Salesforce/wikitext) separately. See the upstream projects for their terms. CMake fetches pinned versions of [nlohmann/json](https://github.com/nlohmann/json) and [stb_image_write](https://github.com/nothings/stb).

## Neuron-aware scrambling and index prediction

[Open the viewer](ViewNeuron.cmd) · [Results and reproduction](NEURON.md)

![Neuron-aware chunk positions and index prediction hit rates](docs/results/neuron/pulse.png)

The spiking decoder uses neighboring neuron points to predict quantized indices. The compressed model matched 72,778 of Qwen's 73,728 top-token choices across three disjoint samples. It stores an index only on a miss. Misses still cover 94.84% of matrix weights. Against a direct codec with identical recovered weights, the prediction method saves 1.28 MB.

```powershell
.\ViewNeuron.cmd
.\build\SpikingRenderer.exe recover --dir out/neuron --mode pulse --distilled 1
```

## Adaptive spatial representation

[Open the adaptive viewer](ViewAdaptive.cmd) · [Full experiment](ADAPTIVE.md) · [Restore the 499 MB model](ADAPTIVE.md#restore-a-checkpoint)

![Learned chunk points by tensor on the left and 255 shared points with coding rates on the right](docs/results/adaptive/spatial8.png)

The adaptive decoder shares 255 learned 3D points across 3.86 million matrix chunks. On 32,768 fresh next-token predictions the 499.05 MB spatial model agreed with the original 98.63% of the time. The previous 563.69 MB quantizer reached 98.45%, and a new 499.51 MB scalar control reached 98.76%. The new format removes separate numerical corrections. Its per-weight indices still take about 99% of the payload.

```powershell
.\ViewAdaptive.cmd
.\build\SpikingRenderer.exe recover --dir out/adaptive --mode spatial8
```

## Paired spiking networks

[Open the paired viewer](ViewPair.cmd) · [Read the experiment](DUAL.md) · [Compare all rates](docs/results/dual/comparison.csv)

![Learned weight distributions on the left and learned rank estimates on the right](docs/results/dual/comparison.png)

Each group of 128 scrambled weights has two points. The left network encodes the sorted values. The right network encodes the rank at each position before sorting. This removes the full 432 MB order map. The 563.85 MB reconstruction matched Qwen's top token on 8,040 of 8,192 held-out positions with quantized corrections and distillation. Direct quantization at a similar size matched 8,069. See [DUAL.md](DUAL.md) for the controls, generated replies and standalone recovery commands.

```powershell
.\ViewPair.cmd
.\build\SpikingRenderer.exe recover --dir out/dual --mode pair8 --distilled 1
```

## Original single-cloud experiment

The following commands and file formats describe the earlier `train` path. It learns one 3D point per group and supports a separate lossless correction stream.

[Launch the Windows viewer](View.cmd) · [Recovery measurements](RESULTS.md)

![Qwen coordinates colored by tensor type](docs/results/learned/render.png)

Orange shows token embeddings, teal shows MLP gate projections, blue shows up and down projections, magenta shows attention matrices and white shows one-dimensional tensors. These labels are applied **after** training. Positions depend on weights alone. Clouds can overlap and additive blending mixes the colors. The camera frames the dense part of the distribution using the 99.5th percentile radius. Distant outliers, especially one-dimensional tensors, remain in the data and may be outside the frame.

### Explore the cloud

Double-click `View.cmd`. Drag to orbit, scroll to zoom, use Space to pause or resume rotation, R to reset and Esc to close. The viewer reads the saved coordinates once. It needs no Qwen model or side data for `--color xyz`. The tensor colors in the launcher also use the saved safetensors header.

```powershell
.\build\SpikingRenderer.exe view --angle 126 --zoom 0.95 --color tensor
.\build\SpikingRenderer.exe render --angle 126 --zoom 0.95 --color xyz --out out/learned/coordinates.png
.\build\SpikingRenderer.exe render --color tensor --angle 126 --zoom 0.95 --exposure 0.78 --frames 300 --width 1600 --height 1000 --out build/orbit/cloud.png
ffmpeg -framerate 30 -i build/orbit/cloud_%04d.png -frames:v 300 -pix_fmt yuv420p -c:v libx264 -preset fast -crf 15 -movflags +faststart out/learned/orbit.mp4
```

## Recover weights from saved data

The default directory is `out/learned`. Each recovery command writes a full BF16 safetensors file there. The file it writes will replace a previous run of the same mode. Use a separate `--dir` for a new experiment. The original Qwen checkpoint is unnecessary for decoding.

```powershell
.\build\SpikingRenderer.exe recover --mode protected
.\build\SpikingRenderer.exe recover --mode exact
Get-FileHash .\models\qwen2.5-0.5b-instruct.safetensors, .\out\learned\exact.safetensors
```

Each mode reads `network.bin` (shared rank means and parameters), `layout.bin` (the original header) and `seed.txt`. Keep the additional files for the desired recovery path together with them. The neural decoder reads only the three coordinates for each chunk and its shared parameters. Order and corrections are applied separately.

| Mode | Additional files | Reconstruction |
|---|---|---|
| `xyz` | xyz.fp16 | Decode ranks and assign their mean to each chunk position. Positions are unknown. |
| `rank` | order.u7 | Assign the shared training-set mean for each rank to its correct position. |
| `ordered` | xyz.fp16, order.u7 | Decode each point, sort the estimates and place them at their original indices. |
| `refined` | ordered files plus detail.q4 | Add quantized error corrections. |
| `protected` | refined files plus vectors.bf16 | Restore all 1D tensors verbatim. |
| `exact` | ordered files plus exact.rice | Apply lossless BF16 corrections with page checksums. |
| `control` | order.u7, control.q4, vectors.bf16 | Repeat the protected method using rank means alone. |
| `control-exact` | order.u7, control.rice | Repeat the lossless method using rank means alone. |

The last two controls require training with `--controls 1`. The correction streams are specific to the corresponding predictor and scramble. Mixing files across runs invalidates results. The exact stream also depends on reproducing the predictor's floating-point rounding. Verify the recovered SHA-256 before using the output on a different GPU or toolchain.

## Build and reproduce

Tested on Windows with Visual Studio 2026 C++ tools, Ninja, CMake 4.4, CUDA 13.3 and an RTX 5080. CMake downloads pinned headers for nlohmann/json and stb_image_write. The model script checks the SHA-256 of the [Qwen2.5-0.5B-Instruct weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors), configuration and tokenizer. Python is optional for the core application. CTest runs an additional synthetic round trip when Python is available.

```powershell
.\build.ps1
.\fetch-qwen.ps1
.\build\SpikingRenderer.exe train --dir out/repeat --seed 42 --steps 8000 --ticks 8 --controls 1 --color tensor
foreach ($mode in 'xyz','rank','ordered','refined','protected','exact','control','control-exact') {
    .\build\SpikingRenderer.exe recover --dir out/repeat --mode $mode
    if ($LASTEXITCODE) { throw "Failed to decode $mode" }
}
```

Budget about 10 GB of disk for a full run including the original and all eight expanded checkpoints. Each individual reconstructed checkpoint is 988 MB. To fit the whole file in memory the application needs several GB of free GPU and host memory. The loader accepts one dense BF16 safetensors file with finite values, contiguous nonempty tensors, each divisible by 128, and between 32 chunks and 2,147,483,647 weights total. Shards, quantized formats and extreme values outside the scale range of the FP16 bottleneck are outside the tested scope.

## Independent evaluation

The separate evaluator uses CUDA PyTorch and Hugging Face's Qwen2 implementation. The tested environment had Python 3.14, PyTorch 2.11.0+cu128, local Transformers 4.57.3, tokenizers 0.22.2 and safetensors 0.8.0. Evaluation, PLY export and the paired experiment's optional distillation and packaging use Python. The network training, rank encoding, weight reconstruction and renderer all run in the native application.

```powershell
# Run the installation line once in a Python environment with CUDA PyTorch.
python -m pip install --target build/hf --only-binary=:all: transformers==4.57.3 safetensors==0.8.0
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
python tools/evaluate.py --dir out/repeat
python tools/export_cloud.py --dir out/repeat
```

## What the network learns

1. [data.cu](src/data.cu) scrambles indices bijectively across each tensor and sorts each 128-value group. The separate permutation stream stores the original lane of each rank in seven bits. Changing the seed requires retraining or re-encoding the source.
2. [network.cu](src/network.cu) estimates a shared 128-value mean rank profile on training data. It centers each chunk on that profile and divides the residual by its RMS. At eight ticks, each group of 16 consecutive ranks enters the same learned projection and 128 leaky integrate-and-fire neurons. Two and four ticks pool adjacent ranks.
3. A learned linear projection of the binary spike sequence produces three coordinates. Multiplying all three by the residual RMS folds scale into position. The saved code is exactly six bytes per chunk, with no extra per-chunk normalization channel. The linear decoder uses three populated WMMA lanes, then adds the shared mean. The remaining 13 lanes are zero padding.
4. The objective combines normalized rank reconstruction, a small firing penalty and a similarity term. The last term compares overlap of Gaussian projections on the XY, XZ and YZ planes against a similarity computed from the original weights. It is a pairwise analytic training term. Training uses no posed target images and does not backpropagate through final PNG rasterization. Gradients use backpropagation through time with a triangular spike surrogate and Adam.
5. [render.cu](src/render.cu) applies a common translation and uniform magnification for viewing. Gaussian splats, bloom and tone mapping affect appearance. The [PLY exporter](tools/export_cloud.py) retains all raw positions at their original scale and verifies them after export.
6. [codec.cpp](src/codec.cpp) codes changes in residuals in monotone BF16 integer space, with Rice codes and a literal fallback. The lossy path in [data.cu](src/data.cu) uses 64 bytes of nibble codes, a BF16 step and two exact exceptional values for each 128-weight chunk.

## Research context

[Weight-space learning](https://arxiv.org/abs/2510.02096) inspired using model parameters as data. [SpikingNeRF](https://arxiv.org/abs/2309.10987) motivated mapping ordered samples to time, and [adaptive time-step training](https://arxiv.org/abs/2507.23033) motivated supporting different temporal budgets. The sorted-weight autoencoder and correction streams here are an independent experiment.
