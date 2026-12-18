# How much of Qwen survived?

> This report records a local run. The repository includes measurements and images. Generate the model files under `out/` before using the recovery commands or viewer. See the [setup guide](README.md#quick-start).

For the newer paired spiking networks, see [the comparison with direct quantization](DUAL.md). The results below cover the earlier single-cloud experiment.

The learned 3D representation preserved useful information about sorted weight distributions. **The points alone failed to recover the language model.** With a rank map, quantized corrections and 143,104 bytes of protected bias and normalization values, the reconstructed model matched 949 of the original model's 990 top token choices. A separate lossless path reproduced the entire file exactly.

The comparison that isolates the value of the learned points is `protected` versus `control`. Both paths use the same order map, same correction budget and same original 1D vectors. The predictor in the control is a single mean rank profile, and its corrections are recomputed for that predictor. Adding the point cloud reduced top-choice disagreements from 76 to 41. The point cloud costs 23.16 MB extra. The control used **less** total space. This is a single experiment with one model and one seed.

## Recovery from saved data

Input was [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors), 290 BF16 tensors, 494,032,768 values, 988,097,824 bytes. Sizes below use decimal MB and include the full network, seed, header and every data stream required by that mode. The expanded safetensors output is always 988,097,824 bytes. Keeping all controls, all expanded files, evaluation results, and visualizations side by side takes about 9.77 GB.

| Mode | Stored MB | BF16 values identical | Matrix relative L2 error | Matched Qwen top choice | Correct next tokens | Mean KL in nats |
|---|---:|---:|---:|---:|---:|---:|
| Original | 988.10 | 100% | 0 | 990/990 | 545/990 | 0 |
| [xyz](docs/results/learned/xyz.csv) | 23.27 | 0.0176% | 99.610% | 0/990 | 0/990 | 9.91038 |
| [rank](docs/results/learned/rank.csv) | 432.39 | 0.8265% | 25.573% | 0/990 | 0/990 | 9.83484 |
| [ordered](docs/results/learned/ordered.csv) | 455.55 | 1.7133% | 12.336% | 12/990 | 11/990 | 10.46637 |
| [refined](docs/results/learned/refined.csv) | 725.73 | 13.6917% | 1.359% | 875/990 | 532/990 | 0.09299 |
| [control](docs/results/learned/control.csv) | 702.71 | 8.3808% | 2.886% | 914/990 | 540/990 | 0.06909 |
| [protected](docs/results/learned/protected.csv) | 725.87 | 13.7046% | 1.359% | 949/990 | 543/990 | 0.02003 |
| [exact](docs/results/learned/exact.csv) | 830.58 | 100.0000% | 0.000% | 990/990 | 545/990 | 0.00000 |

- **xyz** uses each point to predict the sorted values. Without slot labels, every scrambled position in the chunk is treated equally and receives the predicted mean. This is the squared-error estimator under exchangeable positions. It is one explicit reconstruction rule. A two-value example demonstrates the ambiguity. Both [3, −1] and [−1, 3] sort to [−1, 3]. A known scramble seed cannot resolve this ambiguity.
- **rank** uses the 7-bit order map and the training mean for each rank. **ordered** adds the learned coordinates. Matrix relative L2 error fell from 25.57% to 12.34%. Its matrix cosine similarity reached 0.992362, yet Qwen's top choice was recovered at only 12 positions. High cosine similarity alone is a poor measure of model behavior here.
- **refined** adds 4-bit residual codes with a scale and two exact exceptions in each chunk. **protected** also preserves all 71,552 parameters from one-dimensional tensors. Just 0.0145% of the values were protected this way. Adding them raised top-choice agreement from 875 to 949. The protected model had 67,705,234 bit-identical BF16 values and 0.6564% relative L2 error across all weights. Overall relative L2 includes the high-energy vectors that are copied exactly.
- **exact** replaces the lossy corrections with a 375,033,524-byte prediction-error stream. The complete representation uses 830,584,716 bytes, 15.94% less than the uncompressed checkpoint. A control using the mean rank profile and its own lossless residual also reproduced the complete file. That control used 819,998,909 bytes. The learned points saved 12,571,979 correction bytes at a cost of 23,157,786 coordinate bytes, so they increased total lossless storage by 10,585,807 bytes. No claim of superior compression follows from the exact match.

The original file, exact reconstruction and lossless control all had the same SHA-256.

```text
fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe
```

## Behavioral test

[The evaluator](tools/evaluate.py) runs the actual Qwen2 causal transformer with each recovered checkpoint and the original tokenizer. BF16 weights are expanded to FP32 for the forward pass. It checks the tied embedding and output weights, then scores the next token at every position except the last in each string, giving each model the same genuine prefix. The first 32 short texts contain 650 scored positions. They informed the choice to protect 1D tensors. A further 16 texts with 340 scored positions were added after that choice. The additional set includes prose, code and several languages.

| Mode | Development agreement | Additional agreement | Additional correct | Additional negative log likelihood |
|---|---:|---:|---:|---:|
| original | 650/650 | 340/340 | 189/340 | 2.16714 |
| xyz | 0/650 | 0/340 | 0/340 | 11.95327 |
| rank | 0/650 | 0/340 | 0/340 | 11.90703 |
| ordered | 10/650 | 2/340 | 1/340 | 13.14353 |
| refined | 576/650 | 299/340 | 188/340 | 2.14812 |
| control | 600/650 | 314/340 | 188/340 | 2.19314 |
| protected | 624/650 | 325/340 | 187/340 | 2.17311 |
| exact | 650/650 | 340/340 | 189/340 | 2.16714 |

Agreement counts matches with the original model's highest-scoring token. Correctness counts matches with the actual next token. Mean KL uses the full original and recovered next-token distributions. This small, authored probe cannot establish general capability retention, long-context quality, or agreement on free-running generations. The 95.86% overall agreement is specific to these prefixes. [Machine-readable results](docs/results/learned/recovery.json) include per-group numerical metrics and both text splits.

## Learned geometry and training

The source was scrambled across chunks independently inside each tensor with seed 42, then sorted into 3,859,631 chunks of 128 values. A direct check reversed scrambling and sorting with lane IDs and confirmed exact recovery before compression.

The encoder received no tensor labels or chunk indices. It used eight ticks, 128 leaky integrate-and-fire neurons and an FP16 triple per chunk. The global rank intercept was fitted only on training rows. Every seventeenth row starting at zero was excluded from optimization. That reserves 227,038 chunks. Validation used 16,384 distinct stratified rows from this set. Training sampled 8,000 batches of 1,024 with replacement from the remaining rows. Normalized validation reconstruction MSE fell from 1.00630 to 0.326944, and the first validation batch finished with 24.77% of neuron-ticks firing. This metric covers normalized ranks before the final FP16 storage and sorted readback. The weight comparisons above cover the entire file after recovery. [Training log](docs/results/training.log).

The PLY was read back and checked against every stored XYZ coordinate. With labels added only for inspection, the embedding and MLP gate populations show different centroids. The gate and attention centroids are relatively close. The [group statistics](docs/results/learned/cloud.json) describe this particular coordinate system. Axis orientation is arbitrary. Weight scale and rank distributions influence the positions, so the groups do not establish semantic understanding. The dense-region framing omits some distant points, particularly the 559 chunks of 1D parameters. The PLY includes them.

## Verification

- Windows, RTX 5080, SM 120, CUDA 13.3 and MSVC 19.51. Both CTest tests passed. Compute Sanitizer memcheck reported zero errors on the native self-test.
- A [synthetic round trip](tests/roundtrip.py) removed its source before decoding all eight modes. The tests covered non-power-of-two counts, a partial final batch, exact byte comparison, protected vectors and rejection of damaged data.
- A separate 32-update [Nsight Systems training trace](docs/results/learned/train-trace.csv) recorded all three WMMA product variants, including 96 transpose-left and 64 transpose-right gradient launches. The [recovery trace](docs/results/learned/recover-trace.csv) shows 3,770 decoder products. [Disassembly](docs/results/learned/tensor-instructions.txt) contains HMMA.16816.F32 instructions in all variants. The Tensor Core operations are dense. These checks establish the execution path, with no utilization or energy claims.
- The updated viewer presented frames in bounded smoke tests. The 10-second orbit decoded successfully at 1600 × 1000, 300 frames, 30 fps. A contact sheet was inspected. Manual input controls were not independently exercised.
