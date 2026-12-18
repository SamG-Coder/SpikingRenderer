# Do spatially aligned corrections transfer to new text?

[Open the CUDA viewer](ViewDebug.cmd) · [14B results](docs/results/history/14.json) · [32B results](docs/results/history/32.json) · [Previous flow study](DEBUG.md)

**The learned map made the updates agree with each other much more on the training text. Most of that advantage disappeared on different text.** We kept the original rank-88 child as the reference. Each new child has its own independently decoded 299,991,128-byte ZIP. The history buffer and spatial map guide training and add zero inference bytes.

![Matched training and test comparisons](docs/results/history/comparison.svg)

## What changed on the test set

Each comparison uses 172,032 identical WikiText-2 next-token decisions. Agreement is the fraction of positions where a child chooses the same top token as its own uncompressed donor. The columns headed “Change” count additional matches over the original child.

| Training method | 14B agreement | Change | 32B agreement | Change |
|---|---:|---:|---:|---:|
| Original rank-88 child | **60.275%** | — | **58.616%** | — |
| Ordinary continuation | 60.189% | −147 | 58.544% | −124 |
| Error history | 60.141% | −231 | 58.518% | −168 |
| History + base XYZ | 60.160% | −197 | 58.480% | −233 |
| Learned XYZ | 60.106% | −290 | 58.490% | −217 |
| Adaptive splits | 60.119% | −268 | 58.411% | −353 |
| Shuffled splits | 60.198% | −132 | 58.520% | −165 |

All twelve continuations gained between 446 and 547 matches on the 24,576 training positions, yet every one lost test matches. Weighting by history alone cost 84 test matches against ordinary continuation with 14B and 44 with 32B. The 32B interval for this difference includes zero. No continuation improved actual next-token accuracy either.

### The trade-off

The original base, rank-88 and rank-352 children all missed **60,210** positions for 14B and **63,072** for 32B. At the other extreme, all three matched on **89,458** and **86,743** positions, respectively. We use these sets to distinguish recovering a stubborn error from losing a previously reliable match. The chart reports them as subsets. Other positions also contribute to the net change.

On 32B, ordinary continuation fixed 678 persistent errors and lost 601 unanimous matches. Adaptive splitting fixed **889** persistent errors and lost **828** unanimous matches. Across all positions it gained 2,242 matches and lost 2,595. A within-matrix shuffle with identical group sizes beat the learned split by 188 matches. The paired 95% interval for split minus shuffled was −0.157 to −0.061 percentage points.

The 14B adaptive model fixed 997 persistent errors and lost 877 unanimous matches. Across all positions it gained 2,378 matches and lost 2,646. It trailed the shuffled control by 136 matches, with a paired interval of −0.127 to −0.031 percentage points.

The next experiment should estimate update directions on several disjoint training samples and share gradients only where those directions agree across samples. A separate validation set can choose when to stop. The test results here give no reason to replace the original compressed children.

## What the renderer revealed

After [building on Windows](README.md#build-and-reproduce), run `ViewDebug.cmd --debug transfer --atlas 1` for 32B. Add `--dir docs/results/debug/14` to switch donor. The captures include 46,080 output rows across 72 matrices. No teacher cache is needed for the interactive views. Press **A** to switch between the 3D cloud and the atlas. The arrow keys select a block. Cooler colors indicate less conflict within a cell.

| Key | Pass | Left | Right |
|---|---|---|---|
| **6** | `history` | First-pass gradients on the learned map | Accumulated gradients on the next two passes over the same windows |
| **7** | `split` | First-pass conflict with the original XYZ groups | Same gradients with the learned groups and adaptive splits |
| **8** | `transfer` | Familiar training windows | Separate validation windows, with the same checkpoint and loss |

![32B frozen comparison on familiar and separate prefixes](docs/results/history/transfer_32.png)

The **transfer** view is the most informative. We froze the end of the first pass and measured gradients again on 64 training and 64 validation windows, 8,192 positions per set. Both probes used uniform weights. The row directions that defined the learned map had a mean cosine similarity of **0.580** and **0.578** with gradients on the familiar sample for 14B and 32B. The corresponding validation values were **−0.009** and **−0.003**. A value near zero indicates very little average directional alignment. This is evidence of weak transfer under this training setup.

| Frozen gradient conflict | 14B training | 14B validation | 32B training | 32B validation |
|---|---:|---:|---:|---:|
| Base XYZ | 74.77% | 74.80% | 74.75% | 74.88% |
| Learned XYZ | 61.19% | 73.86% | 60.78% | 73.64% |
| Adaptive splits | 58.66% | 71.35% | 58.31% | 71.18% |
| Same groups shuffled | 72.30% | 72.24% | 72.28% | 72.31% |

For each cell we divide the length of its summed row gradients by the sum of their lengths and subtract from one. Parallel gradients have zero conflict. Equal and opposite gradients have 100% conflict. A group with zero total activity has zero conflict. We aggregate by total gradient magnitude within each matrix and average matrices by row count. Atlas bins show channel averages and may differ from the aggregate. This measures cancellation of training gradients. The earlier flow diagnostic measured displacement of re-encoded points.

![32B before and after learning the groups](docs/results/history/split_32.png)

On the gradients used to build the map, conflict fell from 74.65% to 41.81% for 32B. It reached 49.63% over the next two training passes. This looked encouraging until we ran the frozen comparison. Repeating familiar text can make a spatial fit look more transferable than it is.

[14B history](docs/results/history/history_14.png) · [14B splits](docs/results/history/split_14.png) · [14B transfer](docs/results/history/transfer_14.png) · [32B history](docs/results/history/history_32.png)

## How the experiment works

1. **Start from the same child.** Restore the trained narrow child's signed spike readouts, biases and normalization vectors. Sample 192 of the original 1,280 training windows without replacement using seed 104. Reuse that sample for three passes of 96 two-window updates. All branches keep the existing readout ranks 88, 44 and 44. The teacher target contains its top 64 probabilities plus a single remaining-mass bucket. Those 64 tokens account for 93.54% of average probability for 14B and 93.80% for 32B.
2. **Track persistent errors.** Seed each prefix with the base, narrow and wide children's hits and misses. Compare the new prediction with its preceding visit and track lost and recovered matches with a decay factor of 0.5. Before each visit assign weight `1 + 1.5 × miss fraction + 2 × recent losses + 0.5 × recent recoveries`, normalized to a batch mean of one. Only the 0.12-weight donor top-token cross-entropy term uses these weights. The distribution KL term stays uniform. The ordinary continuation control uses weight one throughout.
3. **Learn a response map.** Accumulate negative loss gradients at the output factor of each spiking readout during the first history pass. We use “velocity” for these update directions. The optimizer's actual parameter step also includes clipping and AdamW scaling. Within each matrix, concatenate each unit direction with centered, scaled base XYZ weighted by 0.10. Fit the top three principal components and align them to the base cloud by orthogonal Procrustes. Restore that matrix's centroid and RMS radius. The first three components explain roughly 30% of the combined variance. This fits a training map on top of the frozen spike encoder.
4. **Split conflicting groups.** Partition the original or learned positions into 2,880 cells of 16 rows using median splits along the highest-variance axis. Within each matrix consider the highest-conflict quarter with conflict at least 0.4. Initialize two groups from the most opposed directions, require a negative dot product between them and run eight spherical two-means iterations. Reject groups with fewer than two members. Both donors ended with 3,582 cells. The shuffled control permutes the same cell labels inside each matrix.
5. **Train with those neighborhoods.** On passes two and three blend each emitted row's gradient with its cell mean, 25% individual and 75% shared. Autograd then routes the resulting signal through the original signed spike banks. The input-side factors and vector parameters have no grouping hook. All spatial arms resume the same first-pass history checkpoint. Every pass restarts AdamW with a cosine schedule from 0.000023 for readout coefficients and 0.000030 for vectors to 10% of those rates. We kept the last update for every arm.
6. **Verify the archive.** Pack each child independently, extract it in a clean directory, run the C++ decoder and check every BF16 weight against the separate PyTorch fold. Score the decoded models with BF16 transformer blocks and FP32 output projection. The reference outputs and archive hashes are checked before the report is generated. Training counts in the chart use the final decoded checkpoint, distinct from online training counters.

Training, validation and test windows use their respective dataset splits. The child had already trained on these training windows in the original donor study. This is a continuation study with one seed, one shuffle, one weighting schedule and a previously inspected test set. All controls use the same compact teacher targets. Paired 95% intervals use 10,000 resamples of whole test windows and do not account for multiple comparisons or training seeds. Donor agreement and next-token accuracy are reported separately. We did not assess chat quality.

## Reproduce

Use the model archives and teacher caches from [the original donor study](DONORS.md#reproduce) and [the renderer capture](DEBUG.md#evidence-and-reproduction). The scripts use `out/history` by default. The following commands use the local donor cache for scratch space and the twelve child ZIPs. Use a fresh work directory for another trial.

```powershell
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:OPENBLAS_NUM_THREADS = '1'
$cache = Join-Path $env:LOCALAPPDATA 'SpikingRenderer/donors'
$states = Join-Path $cache 'states'
$work = Join-Path $cache 'history'
python tools/history_prepare.py --dir $work --cache "$cache/debug" --states $states
python tools/history_train.py --dir $work --methods history plain
python tools/history_train.py --dir $work --methods xyz velocity split shuffled
python tools/history_transfer.py --dir $work --states $states
python tools/history_score.py --dir $work --states $states
python tools/history_report.py --dir $work --states $states
ctest --test-dir build --output-on-failure
python -m unittest discover -s tests -p '*_checks.py' -v
```

The archives stay local at `$work/<donor>/<method>/rate-kl-adapter.zip`, with `14` or `32` for the donor and `plain`, `history`, `xyz`, `velocity`, `split` or `shuffled` for the method. The public files include aggregate counts, checksums, paired comparisons, per-matrix diagnostics and compact renderer sidecars.
