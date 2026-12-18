# Teaching a compressed 0.5B child with 14B and 32B donors

[Measurements and intervals](docs/results/donors/scores.json) · [Per-layer data](docs/results/donors/layers.json) · [Training](tools/donor_train.py) · [Reproduction steps](#reproduce)

We trained the same compressed Qwen2.5-0.5B-Instruct child with full 14B and 32B donors. **The child learned some of each donor's preferences.** The 32B-trained spiking child predicted 904 more actual next tokens correctly than the 14B-trained one, but the strongest child on this metric learned from text alone. The 98% agreement goal remains far away. Quadrupling the number of learned correction coefficients did little for either donor.

![Comparison of standalone models, donors and child controls](docs/results/donors/comparison.svg)

The [renderer follow-up](DEBUG.md) traces the changes to individual channels, checks how many answers were gained and lost, and reruns the wide child at half the correction learning rate.

## What the child learned

Each column uses the same reference for every row. The standalone 14B and 32B donors scored 50.240% and 51.661% next-token accuracy respectively. The original 0.5B reached 39.342%. Here are the generated corrections at the original budget, alongside their starting point.

| Training target | Match with 14B | Match with 32B | Accuracy | Perplexity | Finished chats |
|---|---:|---:|---:|---:|---:|
| Before training | 56.610% | 54.911% | 39.316% | 31.05 | 23 / 24 |
| Text only | 56.299% | 55.215% | 43.538% | 19.25 | 22 / 24 |
| Original 0.5B | 56.752% | 55.081% | 39.375% | 31.23 | 23 / 24 |
| 1.5B | 58.849% | 57.102% | 40.610% | 26.75 | 23 / 24 |
| 14B | 60.275% | 58.067% | 41.397% | 24.72 | 24 / 24 |
| 32B | 59.769% | 58.616% | 41.922% | 23.99 | 22 / 24 |
| 14B and text | 58.679% | 57.280% | 43.022% | 20.12 | 23 / 24 |
| 32B and text | 58.500% | 57.361% | 43.134% | 20.02 | 24 / 24 |

For the best accuracy on this corpus, the text-only child wins. For a balance of accuracy and similarity to 32B, the **32B and text** child is the most promising of the tested spiking models. Compared with donor-only training, it got 2,085 more actual tokens right (+1.212 points) and matched 2,159 fewer 32B choices (−1.255 points). Compared with training on text alone, it gave up 695 correct tokens (−0.404 points) and gained 3,691 matches with 32B (+2.146 points). It finished all 24 prompts.

The 50/50 mix was an exploratory follow-up. Its donor-specific advantage on disagreements was smaller than with donor-only training (+0.472 points, paired 95% interval +0.367 to +0.576). Training the child on more real examples or varying that mix would be worth testing before increasing the correction budget again.

## Can we tell which model taught the child?

Yes, on these inputs. The two large donors agreed on 72.466% of their top choices. That leaves 47,367 disagreements. On those prefixes the 14B-trained child chose the 14B answer 14,507 times and the 32B answer 10,709 times. The 32B-trained child chose the 14B answer 13,639 times and the 32B answer 11,656 times. Each child can also choose a third token.

**Both children still picked the 14B answer more often.** To measure donor-specific transfer, we compare matches under the actual assignments to matches after swapping the two teachers for scoring. The real pairings produced 1,815 more matches over 94,734 child decisions, a gain of **1.916 percentage points** (paired 95% interval +1.732 to +2.105). Stored corrections gave a similar +1.930 points. The signal is present with either correction method.

| Spiking child | Reference | Before training | After training | Extra matches | Gain in points [95% interval] |
|---|---|---:|---:|---:|---:|
| 14B donor | 14B | 56.610% | 60.275% | 6,305 | +3.665 [+3.499, +3.835] |
| 32B donor | 32B | 54.911% | 58.616% | 6,374 | +3.705 [+3.539, +3.871] |

The larger donor improved actual next-token accuracy. Training on 32B instead of 14B gained 904 correct choices (+0.525 points, +0.457 to +0.593). The original 0.5B model already agreed more often with 14B than with 32B. Ranking the donors by their own agreement percentages alone would miss this distinction. Reaching 98% requires 168,592 matches. The 14B and 32B spiking children fell short by 64,900 and 67,754 respectively.

## Does more storage help?

| Corrections | ZIP bytes | Bytes before packaging | 14B match with 14B training | 32B match with 32B training |
|---|---:|---:|---:|---:|
| Generated | 299,991,128 | 300,019,582 | 60.275% | 58.616% |
| Stored | 299,990,840 | 300,019,294 | 60.322% | 58.639% |
| Generated at four times the rank | 345,407,576 | 345,436,030 | 60.119% | 58.576% |

The 300 MB target is a comparison point. The smaller archives fit after compressing the layout metadata. The untrained base occupies 284,851,334 bytes. Ranks, training schedules and ZIP contents are detailed below.

At matched parameter count the stored factors led by 82 matches for 14B and 39 for 32B. The intervals for generated minus stored were −0.123 to +0.029 and −0.096 to +0.050 points. Neither establishes an advantage. The larger generated models lost 268 matches with 14B (−0.156 points, −0.260 to −0.054) and 68 with 32B (−0.040 points, −0.141 to +0.063).

The extra capacity changed **which** tokens were right. Of 28,527 positions where 32B was correct and the starting child was wrong, the original readout fixed 5,641 and the larger one fixed 6,177. Across all positions the larger model gained 836 more correct predictions than the smaller one but lost 876 more previously correct answers. This net loss of 40 explains why the added capacity did little for accuracy. The larger variant slightly reduced perplexity for both donors. Other learning rates or training lengths could change these results.

## Inside the child

![Changes in similarity across all 24 child blocks and both donors](docs/results/donors/blocks.svg)

The [full block comparisons](docs/results/donors/layers.json) cover all 24 child blocks against every block in the 48-layer 14B and 64-layer 32B models. Linear centered kernel alignment (CKA) compares the pattern of similarities among token representations, allowing different hidden widths. We measured two validation windows. The raw CKA matrices were nearly uniform in the middle blocks. The [scores](docs/results/donors/scores.json) include raw and normalized summaries at matching relative depth.

For the exploratory heatmap we excluded each window's first position, centered the remaining 254 vectors, normalized each to unit length and recomputed CKA. The plotted values subtract the untrained child's similarity to the same donor. The diagram measures representation change on a small sample. It cannot establish that any particular neuron was copied or that a block caused the accuracy change.

## What crossed from donor to child

The four standalone references are the original Qwen2.5-Instruct weights. [14B](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/tree/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8) and [32B](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/tree/5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd) have separate input embeddings and output heads. The [streaming runner](tools/donor_stream.py) verifies the [pinned shard hashes](tools/donors.json), loads the tensors for one block at a time and runs all independent 128-token windows through that block before advancing. A block may span two shards. This ran on one 16 GB GPU.

Each donor provides a full next-token distribution and its top choice. The child starts with the same [0.5B rate codec and protected chat markers](GENERATOR.md#protecting-the-chat-markers) in every run. The codec's frozen spiking network was previously trained on 1.5B. Its channel assignments stay fixed. The new transfer comes from supervising the child's outputs. Neither larger donor supplies stored weights to the ZIP.

* **Text** trains on the true next tokens without a donor. **Self** uses the uncompressed 0.5B checkpoint as teacher. **1.5B** repeats the smaller donor comparison under the same scoring and training conditions as 14B and 32B.
* **Generated** learns two banks of BF16 readout coefficients per matrix. The spiking decoder reconstructs correction factors for the down, attention output and attention value projections in all 24 blocks. Their ranks are 88, 44 and 44. **Stored** learns the same number of BF16 parameters as explicit rank 44, 22 and 22 factors. The larger generated arm quadruples the ranks to 352, 176 and 176 while keeping the same learning rate. All methods also tune the existing bias and normalization vectors.
* Every training run uses 640 AdamW steps, the same 163,840 WikiText-2 training positions, seed 17, a vector learning rate of 0.00015 and initial correction learning rate of 0.00012792. The objective is KL divergence plus 0.12 times cross-entropy on the donor's top choice, with weight-change regularization. Text uses 1.12 times next-token cross-entropy. After seeing the accuracy gap on the 14B runs, we added a 50/50 average of the donor and text objectives with the same regularization. The combined arm uses the original generated ranks. Validation loss is logged on 1,024 positions. Every arm keeps step 640. Losses against different targets are not directly comparable.
* The [training cache](tools/donor_train.py) contains normalized train and validation states and the donor output head. It excludes test states. Tokenizer bytes match across models. To train the child the runner projects the donor distribution onto the first 151,936 entries and renormalizes. It rejects out-of-range training winners. Standalone evaluation keeps all 152,064 rows on 14B and 32B.
* The [native archive check](tools/donor_score.py) recovers each ZIP in a clean directory and checks its SHA-256. The encoder separately verifies every generated projection and unchanged weight against a PyTorch reconstruction. The ZIP includes all reconstruction parameters, checksums and metadata. Only the layout entry uses DEFLATE. The executable, model config and tokenizer are separate. The original comparison uses 300,000,000 bytes on disk as a reference point. The larger arm exceeds that budget by design. Decoding expands to BF16 before inference.

## How to interpret the scores

The [report](tools/donor_report.py) scores all models on identical prefixes in 1,344 disjoint WikiText-2 test windows, with 128 predictions per window. It uses BF16 transformer blocks with SDPA and an FP32 output projection for both donors and children. Earlier studies here used FP32 throughout, so the new smaller-model references are rerun. Chat termination is checked separately on the decoded children with the existing 24 prompts, FP32 generation and a 256-token cap. Reaching the end marker says nothing about response quality. We do not score chat agreement with the two large donors.

The test inputs have been used in earlier experiments. No test labels or test hidden states enter training. Comparisons use one seed. Paired 95% percentile intervals resample whole windows 10,000 times. They measure variation across these windows and exclude training-seed variation. The additional comparisons are exploratory and use no multiple-testing correction. Agreement with a model can rise even as accuracy falls.

## Reproduce

Use the [generator environment](GENERATOR.md) with its `out/generator/base/chat` files, original 0.5B and 1.5B checkpoints and WikiText-2 inputs. Start with a fresh output directory. The two new donors total roughly 95 GB of downloads. The optional `--consume` switch removes verified 14B and 32B shards from the scratch cache as soon as the runner has used them. Omit it to retain local weights. Run the following from the repository root after building.

```powershell
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$cache = Join-Path $env:LOCALAPPDATA 'SpikingRenderer/donors'
$states = Join-Path $cache 'states'
python tools/donor_stream.py --dir $states --cache $cache --sizes 0.5 1.5 14 32 --consume
python tools/donor_train.py --stage prepare
python tools/donor_train.py --states $states --stage train --sizes text 0.5 1.5 14 32
python tools/donor_train.py --states $states --stage train --sizes 14 32 --methods direct wide blend
python tools/donor_train.py --stage pack
python tools/donor_train.py --stage pack --methods direct wide blend --sizes 14 32
python tools/donor_score.py
python tools/donor_score.py --names blend_14 blend_32
python tools/donor_report.py --states $states --include-blend
python tools/donor_chart.py out/donors/scores.json docs/results/donors
python -m unittest discover -s tests -p '*_checks.py' -v
```

For a trained model, extract `out/donors/spike_32/rate-kl-adapter.zip` (or another trained ZIP) to an empty folder and run the decoder. It regenerates the adapted BF16 checkpoint without access to the donor.

```powershell
.\build\SpikingRenderer.exe recover --dir extracted --mode rate --distilled 1 --adapter 1
```
