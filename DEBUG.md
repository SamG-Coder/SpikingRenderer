# Why wider spiking corrections stalled

[Interactive launcher](ViewDebug.cmd) · [Original donor study](DONORS.md) · [CUDA passes](src/debug.inl) · [Replay code](tools/render_probe.py)

We widened the spiking readout of the same Qwen2.5-0.5B-Instruct child from MLP rank 88 to 352 and attention ranks 44 to 176. The compressed archive grew from 299,991,128 to 345,407,576 bytes. The donor, training data, optimizer schedule, vector learning rate, seed and number of steps stayed fixed within each comparison.

**The wider correction changed many answers, but it lost more matches than it gained.** It also left most of the original disagreements untouched. Each row below compares the narrow and wide children with their own uncompressed donor on the same 172,032 next-token decisions.

| Donor | Choices changed | Gained matches | Lost matches | Net | Neither child matched | Best possible switch¹ |
|---|---:|---:|---:|---:|---:|---:|
| 14B | 15,525 | 3,750 | 4,018 | −268 | 64,590 | 62.455% |
| 32B | 15,864 | 3,796 | 3,864 | −68 | 67,398 | 60.822% |

¹ A hypothetical selector that sees the correct donor choice and picks the better of the two top tokens at every position. This bound applies only to choosing between the two existing answers. A different model or a logit mixture can produce a third answer. The 98% target remains far away.

## Inspect the renderer

Build the project, then run `ViewDebug.cmd` on Windows. It opens the 32B donor capture. The bundled `channels.bin` and `flow.bin` pairs contain 46,080 output rows each, with learned coordinates and diagnostics. No Qwen download or Python installation is needed to view them. Use `ViewDebug.cmd --dir docs/results/debug/14` for the other donor.

| Key | View | What to look for |
|---|---|---|
| **1** | Movement | The same channel in both panels, shaded by the size of its weight update relative to the base |
| **2** | Impact | Estimated influence on newly recovered and newly lost validation choices |
| **3** | Conflict | The smaller of the two positive influences per channel, next to the mean number of channels sharing its routing addresses |
| **4** | Step size | Original and halved learning rates at the same wide rank |
| **5** | Flow | Follow the same channels between narrow and wide weights and compare speed with motion cancellation |
| **[** / **]** | Previous / next sample | Pause and move to one of the nine measured models |
| **6 – 8** | [History, split and transfer](HISTORY.md) | Follow training gradients and check how the learned groups behave on different windows |
| **A** | Cloud / atlas | Toggle between the learned 3D coordinates and 24 numbered blocks with 32 bins per projection |
| **← / →** | Block | Cycle through individual blocks and the full model |

Drag to orbit, use the wheel to zoom, press **Space** to pause, **R** to return to the opening selection and **Esc** to exit. Use `--projection down`, `output` or `value` to isolate one projection. For example, to save a still of block 0 from the 14B comparison, run

```powershell
.\build\SpikingRenderer.exe render --dir docs/results/debug/14 --debug impact --atlas 1 --block 0 --projection value --out out/block0.png
```

## Follow the flow

[32B video](docs/results/debug/32/flow.mp4) · [14B video](docs/results/debug/14/flow.mp4) · [32B measurements](docs/results/debug/32/flow.json) · [14B measurements](docs/results/debug/14/flow.json)

![32B channel flow at 37.5 percent wide weights](docs/results/debug/32/flow.png)

These are **weight interpolations**. We only saved the final trained weights. The horizontal axis runs from the rank-88 child to the rank-352 child, with intermediate weights rounded to BF16. We evaluated nine models at 12.5% increments. Narrow, midpoint and wide reproduced their earlier predictions exactly. We used no test decisions to fit these weights. The best points below were identified by inspecting this sweep on the existing test set.

| Fraction of wide weights | 14B donor matches | 32B donor matches |
|---:|---:|---:|
| 0% | 103,692 | 100,838 |
| 12.5% | 103,734 | 100,931 |
| 25% | **103,854** | 101,052 |
| 37.5% | 103,853 | **101,085** |
| 50% | 103,831 | 101,033 |
| 62.5% | 103,803 | 100,977 |
| 75% | 103,686 | 100,958 |
| 87.5% | 103,611 | 100,912 |
| 100% | 103,424 | 100,770 |

**The gains peak early.** At 25% the 14B child matched 60.369% of its donor’s choices. At 37.5% the 32B child matched 58.759%. The 14B difference between those two settings is just one token. The graph connects nine measurements. Its counter shows the nearest measured frame and the matches gained and lost since the preceding sample. The counts cover all test positions even when a single block is visible.

**Endpoint comparisons miss changes along the way.** The 14B and 32B runs changed top token more than once on 4,851 and 4,680 positions. In 607 and 540 cases an intermediate model matched the donor while both endpoints missed. Conversely, 491 and 460 matches disappeared temporarily. All nine samples missed the same 63,983 and 66,858 positions, respectively. This shared error accounts for much of the gap.

### What the motion measures

The archive decoder uses **frozen base routing**. In a separate diagnostic pass we feed the interpolated weights back through that same encoder to look at their response. We preserve channel identity, scrambling, sampling and network weights. These motions show how the representation responds to a change in weights. They do not reconstruct optimizer history or change the actual routing keys used during recovery.

* **Left** shows distance traveled over each equal blend interval, scaled to the 95th percentile across all rows and intervals for that donor. For each row we divided the straight-line distance between endpoints by the total length of the sampled path. The median ratio was about 31% for each donor. Quantization, sorting and the nonlinear encoder can all bend these paths.
* **Right** groups rows into an 8 × 8 × 8 grid using per-axis quantiles at the first frame. We keep those neighborhoods fixed. For each interval, cancellation equals one minus the length of the summed displacement vectors divided by the sum of their lengths. Parallel motion gives zero. Equal opposing motions give one. A stationary cell is assigned zero.
* **Motion control** shuffles the displacement vectors within each matrix 20 times, preserving the same velocity distribution and occupancy. After weighting cells by travel and averaging all eight intervals, measured vs shuffled cancellation was **88.67% vs 88.93%** for 14B and **88.85% vs 89.04%** for 32B. The small difference gives little support for a common direction of motion among nearby channels at this scale. The data do not establish that motion causes a particular prediction change.

The display interpolates coordinates and colors between samples and adds a short fading trail in 3D. The first point uses the first interval's speed. The time cursor moves continuously. The atlas uses the same data without trails. To render the 32B snapshot at 37.5%, run

```powershell
.\build\SpikingRenderer.exe render --dir docs/results/debug/32 --debug flow --time .375 --width 1600 --height 990 --zoom .9 --out out/flow.png
```

## Inspect individual passes

### Movement

![32B donor, same learned coordinates at narrow and wide rank](docs/results/debug/32/movement.png)

The original renderer draws one point per 128-weight chunk. The correction readout samples input and output channels separately. We capture the exact FP16 XYZ values that enter the eight-tick CUDA spike pooling pass and check that its routing keys match training. No geometry is added. Both panels share the same camera, coverage and color scale. We divide accumulated signal by coverage and disable bloom so dense regions cannot appear hot just because many points project to the same pixel. A small number of outliers can lie outside the view. The atlas includes every selected channel.

Each channel is colored by `||Wchild − Wbase||₂ / ||Wbase||₂`. Median relative movement across output rows doubled from **2.572% to 5.120%** for 14B and **2.576% to 5.141%** for 32B. Bright points can also have a small base norm. This pass alone cannot tell whether a change helps.

### Impact and conflict

![Recovered and lost donor choices across the 24 blocks](docs/results/debug/32/impact-atlas.png)

Read each atlas from block 00 at the top to 23 at the bottom. Left to right within each matrix runs in channel order. A bin averages 28 rows in the MLP down and attention output projections and 4 in attention value. The smaller bins make the value projection look noisier.

For each donor we formed two groups on **8,192 validation positions**. In the first group only the wide child matched the donor. In the second only the narrow child matched. We differentiated mean donor-choice log probability at the FP32 midpoint, multiplied each gradient by the wide-minus-narrow weight change, then summed by row or column. The loss group uses the opposite sign. The display clips negative contributions before averaging and uses a logarithmic scale. One micro-nat is one millionth of a natural-log probability unit. These estimates help locate candidates for replay. The exact BF16 replays below measure what happens when we actually change the weights.

![Shared positive influence per channel and routing fan-in](docs/results/debug/32/conflict-atlas.png)

The conflict pass takes the overlap **before** projecting or binning. Two different channels landing on the same pixel cannot create a false positive. Among the 4,608 rows with the largest estimated helpful influence, **902** for 14B and **937** for 32B also ranked in the top 4,608 for harm. The reference for two independent random sets of that size is about 461. This overlap helps explain why a static row mask is difficult to choose. Channel sharing is measured separately over the 16 signed routing banks. It stays fixed across ranks. These measurements do not establish that routing collisions caused the plateau.

## Check the rendered explanation against actual choices

![Gains and losses by narrow logit gap](docs/results/debug/margins.svg)

About 89% of changed decisions had a narrow-model gap below 0.5 between the two leading logits. In the closest bin, below 0.25, widening gained **94** net matches for 14B and **223** for 32B. Elsewhere it lost **362** and **291**. This breakdown is descriptive. The bins were inspected on previously used test windows.

### Controlled replays

All variants use the same prefixes. For 24 one-block replays, we changed only that block's three adapted matrices. We also switched each projection family and the vectors in isolation. For the block filter we kept the blocks that reduced validation negative log likelihood for the donor's top token. The row filter used the signed difference between the two influence maps. Both filters keep narrow vectors.

| Replayed 0.5B weights | 14B agreement | 32B agreement | 14B-trained text accuracy | 32B-trained text accuracy |
|---|---:|---:|---:|---:|
| Narrow | 60.275% | 58.616% | 41.397% | 41.922% |
| Wide | 60.119% | 58.576% | 41.307% | 41.899% |
| Wide blocks selected on validation | 60.234% | 58.599% | 41.368% | 41.902% |
| Wide rows selected on validation | 60.132% | 58.515% | 41.381% | 42.033% |
| Wide rows selected by learned XYZ | 60.315% | 58.707% | 41.405% | 41.983% |
| Same counts, shuffled within matrices | 60.250% | 58.639% | 41.349% | 41.993% |
| Halfway between both decoded weights | **60.356%** | **58.729%** | 41.454% | 42.010% |

* **Row selection overfit validation.** It gained 170 and 120 validation matches, then lost 245 and 173 test matches relative to narrow. Selecting for the actual text instead gained 505 and 357 correct next tokens but lost 349 and 219 donor matches. These are different objectives.
* **Spatial selection was inconclusive.** Each learned axis was split at its eighth quantiles. We used wide rows in cells whose summed signed influence favored them. Against a within-matrix shuffle with the same row counts, the gains were 111 and 118 matches. The paired 95% intervals were −0.008 to +0.138 and −0.003 to +0.139 percentage points. Both include zero.
* **The midpoint helped slightly.** Averaging all changed weights including the vectors in FP32 and rounding to BF16 gained 139 and 195 donor matches over narrow. Paired 95% intervals were +0.005 to +0.156 and +0.038 to +0.190 percentage points. These are diagnostic reconstructions that use both endpoints. No single-archive size is claimed for them.
* **Turning up the correction was unreliable.** We tried 0.5, 0.75, 1, 1.25 and 1.5 times the base-to-child displacement and three narrow-to-wide mixtures. Both donors' validation losses favored 1.25 times the narrow correction. That lost 153 and 76 test matches.

### Training at half the correction learning rate

We retrained both wide children with a correction learning rate of 0.00006396, half the original 0.00012792. The vector learning rate stayed at 0.00015. Each run kept the original 640 steps, training windows, seed, cosine schedule and teacher targets. The native decoder reconstructed each **345,407,576-byte** archive, and a separate calculation verified all 72 adapted matrices and the remaining weights.

| Donor | Median row movement | Donor agreement | Accuracy on actual text | Matches vs original wide | Matches vs narrow |
|---|---:|---:|---:|---:|---:|
| 14B | 2.732% | 60.285% | 41.390% | +285 | +17 |
| 32B | 2.738% | 58.617% | 41.937% | +70 | +2 |

Halving the learning rate brought the size of the weight changes close to the narrow baseline. Agreement largely returned to that baseline too. The 14B gain over the original wide run had a paired 95% interval of +0.083 to +0.249 percentage points. The 32B interval was −0.041 to +0.123. Against narrow, both intervals included zero. A larger update contributed to the regression in the 14B run. The extra capacity showed no clear advantage over narrow at the reduced rate.

The [follow-up experiment](HISTORY.md) tracked persistent disagreements on training windows, weighted those positions more heavily and measured both new matches and damage to previously correct choices on separate windows.

![Same wide rank with original and reduced learning rates](docs/results/debug/32/step.png)

## Evidence and reproduction

| Donor | Original vs wide | Alternative text objective | Reduced-rate control | Ready-to-view data |
|---|---|---|---|---|
| 14B | [Donor replays](docs/results/debug/14/donor.json) | [Text replays](docs/results/debug/14/text.json) | [Training, scores and hashes](docs/results/debug/14/control.json) | [Capture](docs/results/debug/14/channels.bin) · [Movement](docs/results/debug/14/movement.png) · [Impact](docs/results/debug/14/impact-atlas.png) · [Conflict](docs/results/debug/14/conflict-atlas.png) · [Step](docs/results/debug/14/step.png) |
| 32B | [Donor replays](docs/results/debug/32/donor.json) | [Text replays](docs/results/debug/32/text.json) | [Training, scores and hashes](docs/results/debug/32/control.json) | [Capture](docs/results/debug/32/channels.bin) · [Movement](docs/results/debug/32/movement.png) · [Impact](docs/results/debug/32/impact-atlas.png) · [Conflict](docs/results/debug/32/conflict-atlas.png) · [Step](docs/results/debug/32/step.png) |

Start with the archives, scores, teacher states and environment from [the donor study](DONORS.md#reproduce). Training creates new `half_lr_14` and `half_lr_32` directories and refuses to overwrite existing runs. The cache holds the recovered BF16 checkpoints separately. To regenerate all analyses and figures, run

```powershell
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$cache = Join-Path $env:LOCALAPPDATA 'SpikingRenderer/donors'
$states = Join-Path $cache 'states'
python tools/render_capture.py --cache "$cache/debug"
python tools/render_probe.py --cache "$cache/debug" --states $states --target donor
python tools/render_probe.py --cache "$cache/debug" --states $states --target text
python tools/donor_train.py --states $states --stage train --methods half_lr --sizes 32 14
python tools/donor_train.py --stage pack --methods half_lr --sizes 32 14
python tools/donor_score.py --names half_lr_32 half_lr_14
python tools/render_report.py --cache "$cache/debug" --states $states
python tools/flow_replay.py --cache "$cache/debug" --states $states
python tools/render_flow.py --cache "$cache/debug" --video
ctest --test-dir build --output-on-failure
python -m unittest discover -s tests -p '*_checks.py' -v
```

The optional `--video` flag uses FFmpeg with libx264. The bundled flow tracks contain output rows only. For input columns use `--dir out/debug/control/32 --axis column` after regeneration. The `donor` and `text` subdirectories in `out/debug` include both axes for the first three passes. Full frames contain 205,824 points. Windows draws labels in the viewer and saved PNGs. Other platforms render the two color panels without the text overlay.

The archive hashes and all four original endpoints' top choices matched the original evaluation. Test results use 1,344 disjoint WikiText-2 windows of 128 predictions each, BF16 transformer blocks and an FP32 output projection. Validation and test inputs are separate. We have used this test set before, including to inform follow-up experiments. Paired intervals resample entire windows 10,000 times and cover window variation only. One seed and multiple exploratory comparisons limit generalization. Matching the donor's next token says nothing by itself about chat quality.
