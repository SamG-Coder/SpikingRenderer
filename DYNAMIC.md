# Can a spiking renderer use context to improve donor agreement?

[32B replay](docs/results/dynamic/32/context.mp4) · [14B replay](docs/results/dynamic/14/context.mp4) · [Previous training study](HISTORY.md) · [Donor controls](DONORS.md)

**The spatial links retained a weak signal on new text. The readout rarely turned that signal into a better choice.** In the 32B experiment the renderer changed 1,492 predictions, gaining 364 donor matches and losing 343. For 14B it changed 2,470 predictions, gaining 633 and losing 635. At every other changed position both versions missed the donor’s token.

The original rank-88 spiking children remain the default. Each new ZIP is **300,017,758 bytes**, up 26,630 bytes from 299,991,128. We treated 300 MB as a soft target. The ZIP includes the graph, channel statistics, cell assignments, readout, feature scales and selected strength. The separate runtime, tokenizer and model configuration are common to both versions.

## Results

Every method saw the same 1,344 disjoint WikiText-2 test windows, with 128 next-token decisions per window. Each 0.5B child was evaluated against its own full Qwen2.5-Instruct donor. The test set has been used in earlier experiments. We froze the models and selected their strengths on validation before scoring them on this set.

| Metric | 14B donor | 32B donor |
|---|---:|---:|
| Original child agreement | 103,692 / 172,032 (60.2748%) | 100,838 / 172,032 (58.6158%) |
| Contextual child agreement | 103,690 (60.2737%) | 100,859 (58.6280%) |
| Difference in percentage points | −0.0012 | +0.0122 |
| Paired 95% interval in percentage points | −0.0413 to +0.0401 | −0.0180 to +0.0424 |
| Actual next-token accuracy of donor | 50.2401% | 51.6607% |
| Actual next-token accuracy of original child | 41.3969% | 41.9224% |
| Actual next-token accuracy of contextual child | 41.4167% | 41.9265% |
| Persistent misses recovered | 181 / 60,210 | 96 / 63,072 |
| Previously unanimous matches lost | 135 | 84 |
| Original → contextual median batch time | 26.68 → 32.25 ms | 26.81 → 32.26 ms |

The base, rank-88 and rank-352 children define persistent misses and unanimous matches. Those two subsets leave out positions where the three children disagreed. Actual text accuracy improved by 34 and 7 tokens respectively. The paired intervals for both accuracy changes also include zero.

Timings cover the complete forward pass through resident weights on an RTX 5080, with four 128-token windows per batch. We alternated order, synchronized the GPU and used the median of 11 runs after three warmups. These are batch scoring timings. Single-token decoding with a KV cache and chat quality remain unmeasured. The test uses BF16 transformer blocks with FP32 rotary frequencies and output projection. A clean C++ recovery reproduced every original test choice before reranking. Replacing the second half of 32 windows with zeros preserved all 2,048 earlier choices per donor.

## What the renderer can reach

We measured how often the donor winner was available in the child’s candidate list. The implemented readout scores **16** candidates. Wider rows are diagnostic upper bounds obtained by counting how many child logits exceeded the donor winner’s logit. Ties receive the most favourable rank. These ranks are measured after inference and never enter the readout.

| Candidate count | 14B coverage | 32B coverage |
|---:|---:|---:|
| 1 | 60.275% | 58.616% |
| 4 | 82.048% | 80.315% |
| **16** | **91.846%** | **90.633%** |
| 32 | 94.345% | 93.443% |
| 64 | 96.118% | 95.428% |
| 128 | 97.406% | 96.963% |
| 256 | 98.316% | 98.018% |
| 512 | 98.991% | 98.818% |

The actual top 16 missed **14,028** donor choices for 14B and **16,115** for 32B. The smallest favourable ranks covering at least 98% were 196 and 253. At 256 candidates the 32B child would have to make the right selection on at least **168,592 of 168,622** reachable decisions to reach 98%. A wider shortlist alone cannot explain how to make that selection. Even among the 46,223 and 46,999 persistent misses already reachable at 16, the renderer recovered fewer than 0.4%.

## Reading the replay

After [building](README.md#build-and-reproduce), open [ViewContext.cmd](ViewContext.cmd) on Windows. Press **Space** to pause, **Left / Right** or **[ / ]** to step one decision, drag to orbit and scroll to zoom. **R** restores the camera and starting time. The stored traces contain 128 observations of 896 residual channels and aggregate outcome codes. No model download is needed for playback.

![The 32B child recovers the donor choice at token 49](docs/results/dynamic/32/context.png)

Each point is halfway from a channel’s learned position to the weighted centre of its active neighbours. The inference kernel mixes activations using those same weights. Cyan means a negative spike, dark blue means silence and yellow means a positive spike. Orange on the right marks a rejected history update. Overlapping points blend. The two lines show firing and rejection fractions over time. Green ticks mark gains, red ticks mark losses and grey ticks mark changed choices where both versions missed. The first token starts with empty history.

The capture takes the first test window with a changed decision, which was window zero for both donors. The 32B replay gains a match at token 49 and loses one at 121. In the [14B frame at token 108](docs/results/dynamic/14/context.png) both choices miss. The same happens at token 123.

```powershell
.\ViewContext.cmd --dir docs/results/dynamic/14
.\build\SpikingRenderer.exe render --dir docs/results/dynamic/32 --debug context --time 0.94488189 --out build/lost.png
```

## What each component contributed

Each entry is the net change in donor matches relative to the original child. “Selected” uses the strength that maximized agreement on 8,192 validation positions, with ties favouring smaller corrections. “Fixed” uses strength one for every readout. Each row was trained independently.

| Readout | 14B selected | 32B selected | 14B fixed | 32B fixed |
|---|---:|---:|---:|---:|
| Candidate features alone | −41 | +38 | −41 | −9 |
| Add static cell contributions | −10 | +16 | −10 | +27 |
| Uniform neighbours, no history | −18 | −30 | −21 | −58 |
| Activation-weighted neighbours, no history | −24 | +14 | −24 | −67 |
| Always retain history | −7 | +11 | −20 | +12 |
| **Four samples with history rejection** | **−2** | **+21** | **−13** | **+3** |
| Fit links on the first sample only | +15 | +64 | −19 | +49 |
| Fit links on pooled samples | −25 | +40 | −32 | +1 |
| Shuffle the four-sample graph | +15 | −15 | +15 | −15 |
| Continuous drive without spike threshold or history | −26 | +12 | −44 | −27 |

The apparent 32B gain of 64 for a single sample has a paired 95% interval of −0.0035 to +0.0773 percentage points. The proposed four-sample method did not clearly beat any control. Each interval resamples whole paired windows 10,000 times. This is a single training run with one shuffle, multiple exploratory comparisons and no adjustment for multiple testing.

### Do the relationships transfer?

We recomputed gradient directions on separate validation text after fitting the graph. The first two rows measure the mean cosine across linked channels after combining the samples. The last two count links with positive cosine on **all four** validation samples. Each validation sample has only 2,048 positions compared with 40,960 per training sample, so sampling noise can contribute to the drop.

| Link diagnostic | 14B | 32B |
|---|---:|---:|
| Training cosine → validation cosine | 0.529 → 0.065 | 0.524 → 0.047 |
| Shuffled validation cosine | −0.008 | 0.003 |
| Learned links passing all four validation checks | 274 / 3,023 | 262 / 2,980 |
| Shuffled links passing all four validation checks | 197 / 3,023 | 171 / 2,980 |

The model rejected 16.57% and 16.52% of possible history updates after the first token. This changed about 3.41% of channel spikes compared with unconditional retention. Most spike changes did not change the top token.

## Implementation

1. **Freeze the child.** [Capture](tools/dynamic_capture.py) stores the final hidden state, the top 16 token IDs with logit differences, the winner’s log probability and intermediate candidate scores after layers 12, 18 and 22. It reserves slot zero for the exact FP32 argmax. The donor supplies training and validation winners. Only the child and visible input prefix are needed at inference.
2. **Learn the links.** [Training](tools/dynamic_train.py) uses the original 1,280 shuffled, non-overlapping training windows in four groups of 320. For each channel we compute the negative candidate cross-entropy gradient for a multiplicative gain conditioned on 16 fixed random projections of standardized residual activations. We skip unreachable winners in this objective. We average the four unit directions, fit a rank-three map with the previous spatial method and anchor it to the last MLP down-projection’s output coordinates. Among the nearest 16 other channels we keep up to four with positive gradient cosine in every group. Channels without qualifying links retain their own activation. The shuffled control relabels all graph vertices together.
3. **Run the [C++ CUDA kernel](src/dynamic.cu).** Clip standardized activations to ±4. Give each linked neighbour weight `1 / (1 + difference²)`, normalize and mix the channel equally with its weighted neighbourhood. If this drive changes by more than one unit, discard the previous membrane voltage. Otherwise carry 75% forward. Add the drive, emit a signed spike at ±0.8 and reset after firing. Each thread owns one channel for one window. The state starts at zero and never crosses a window boundary.
4. **Score candidates.** The [readout](tools/dynamic.py) uses logit differences, intermediate scores, token ID, embedding norm, prefix repetition, recency, bigram counts and confidence interactions. The 28 static groups of 32 channels come from the original XYZ positions. Each contributes summed logit evidence, spike-weighted evidence and spike-weighted output weights scaled by channel standard deviation. The full readout has 104 fitted coefficients. L-BFGS minimizes candidate cross-entropy plus 0.003 times squared coefficient norm. The spiking dynamics use fixed thresholds. We train the graph and linear readout while leaving the transformer unchanged.
5. **Select and replay.** We searched strengths 0 to 1.5 in steps of 0.25, including the original model at zero. The proposed method chose 0.5 for 14B and 0.25 for 32B, gaining 7 and 10 validation matches. [Scoring](tools/dynamic_score.py) adds the readout to the original ZIP, decodes into a clean directory, verifies the checkpoint and reruns all test positions. [Inference](tools/dynamic_infer.py) supports raw prefixes of 1–128 tokens.

## Reproduce

Start with the [donor study](DONORS.md#reproduce) archives, predictions, teacher states and model metadata. Build the executable and `SpikeMotion` library with [the existing build script](README.md#build-and-reproduce). The public repository includes the code, measurements and replays. The trained ZIPs, weights and teacher states stay local.

```powershell
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$cache = Join-Path $env:LOCALAPPDATA 'SpikingRenderer/donors'
$work = Join-Path $cache 'dynamic'
python tools/render_capture.py --cache "$cache/debug"
python tools/dynamic_capture.py --dir $work --states "$cache/states" --cache "$cache/debug"
python tools/dynamic_train.py --dir $work --cache "$cache/debug"
python tools/dynamic_score.py --dir $work --states "$cache/states"
python tools/dynamic_alignment.py --dir $work --cache "$cache/debug"
python tools/dynamic_render.py --video
python tools/dynamic_infer.py "$work/32/reject.zip" --prompt "The capital of France is"
ctest --test-dir build --output-on-failure
python -m unittest discover -s tests -p '*_checks.py' -v
```

The optional `--video` flag uses FFmpeg with libx264. The PNGs and videos use Windows labels. The raw files include split and archive hashes, training counts, validation grids, paired changes, timings and coverage.

| Donor | Measurements | Spatial checks | Renderer input |
|---|---|---|---|
| 14B | [Results](docs/results/dynamic/14/results.json) | [Alignment](docs/results/dynamic/14/alignment.json) | [Trace](docs/results/dynamic/14/context.bin) |
| 32B | [Results](docs/results/dynamic/32/results.json) | [Alignment](docs/results/dynamic/32/alignment.json) | [Trace](docs/results/dynamic/32/context.bin) |
