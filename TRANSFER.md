# SpikingRenderer

[Parent comparison](docs/results/transfer/results.json) · [Reply counts](docs/results/transfer/replies.json) · [Combined archive hashes](docs/results/transfer/donor/rate-kl.verify.json) · [Training history](docs/results/transfer/teacher/rate-train.json)

## Transfer from Qwen2.5-1.5B-Instruct

The **unmodified [1.5B model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)** is the parent baseline for this experiment. The [unmodified 0.5B model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), its quantized version and two teacher-trained versions were scored independently on the same 172,032 positions from the [rate experiment](RATE.md). The term parent describes its role in this comparison. The two original models are separate checkpoints.

| Model | Agrees with parent | Agrees with original 0.5B | Actual next token correct | Perplexity |
|---|---:|---:|---:|---:|
| **1.5B parent** | 100.00% | 65.79% | **43.59%** | **20.89** |
| Original 0.5B | 65.79% | 100.00% | 39.34% | 30.78 |
| Quantized 0.5B before transfer | 65.72% | 97.18% | 39.28% | 31.02 |
| Quantized 0.5B trained with 0.5B teacher | 65.77% | 97.07% | 39.30% | 30.98 |
| **Quantized 0.5B trained with 1.5B teacher** | **66.37%** | 92.48% | **39.48%** | **29.76** |

Parent agreement counts identical top choices on identical prefixes. Accuracy counts matches to the actual following token. Perplexity is the exponential of average negative log likelihood on that same text, with lower values indicating higher assigned probability. All five models use the same token IDs in 1,344 non-overlapping test windows with 128 decisions per window. The [evaluation script](tools/transfer_report.py) checks the hashes of all five input samples and runs the expanded models in FP32.

The larger teacher produced 1,128 additional matches with the parent and 337 more correct predictions than the untuned quantized model. The paired 95% bootstrap intervals were **+0.56 to +0.75 percentage points** for parent agreement and **+0.13 to +0.26 points** for accuracy, resampling whole windows 10,000 times. It also predicted 230 more tokens correctly than the original 0.5B model. The parent made 7,078 more correct predictions overall. These are observations from one English corpus and one training run. The intervals cover sampling variation across windows.

**The original 98% fidelity target remains unmet.** The untouched small model agreed with the parent on only 65.79% of choices. The earlier 97.18% figure used the untouched small model as reference. Optimizing for the larger teacher traded away some of that fidelity.

## Independent generation

The [greedy evaluation](tools/transfer_replies.py) let each model generate its own text, capped at 256 new tokens for each of 24 fixed prompts. An exact result requires the identical sequence through the end token. The checked-in [summary](docs/results/transfer/replies.json) excludes response text.

| Model | Matches parent through end token | Finishes within limit |
|---|---:|---:|
| 1.5B parent | 23 / 24 | 23 / 24 |
| Original 0.5B | 2 / 24 | 23 / 24 |
| Quantized 0.5B | 4 / 24 | 21 / 24 |
| Quantized with 0.5B teacher | 4 / 24 | 22 / 24 |
| Quantized with 1.5B teacher | 5 / 24 | 18 / 24 |

One extra exact match came with three fewer completed replies than the untuned quantized control. Longer generations need separate evaluation before drawing conclusions about chat quality.

## What was transferred?

1. **Frozen spiking encoder and decoder.** The [native donor path](src/neuron.cpp) trains a shared 128-weight rank representation on the parent for 8,000 Tensor Core updates. The 0.5B model has a different hidden width and layer count. Its own weight chunks pass through the frozen network to produce points. Its spike dynamics, neuron links and entropy tables are fitted on its own quantized targets. The complete ZIP shrank from 298,589,124 to 298,583,277 bytes, including the network. Both archives produced the same SHA-256 checkpoint in a clean decode. This transfers a way to store weights and leaves the smaller model's language predictions unchanged.
2. **Larger teacher for the quantized model.** [Training](tools/transfer.py) used the 1.5B model's next-token distributions to update 71,552 normalization and bias values, leaving every quantized matrix frozen. The control used the unmodified 0.5B teacher with the same starting checkpoint, optimizer, schedule and 40,960 training positions. Each run tested step zero and every 32nd update on 1,024 validation positions, minimizing KL divergence from its own teacher. Both selected step 160. The replacement vectors use the same 143,104 bytes. The teacher is unnecessary for inference. These trials do not measure full matrix retraining.

**Combined run.** The [combined ZIP](docs/results/transfer/donor/rate-kl.verify.json) used **298,583,277 bytes**. Clean recovery gave the same BF16 checkpoint as [teacher training alone](docs/results/transfer/teacher/rate-kl.verify.json). Both ZIPs contain the required spiking network and all model-specific metadata. The 1.5B checkpoint is used only during training and comparison.

![Recipient weight chunks and bit corrections using the frozen 1.5B encoder](docs/results/transfer/donor/rate.png)

## How to reproduce

Use the [setup instructions](README.md#quick-start) and create the [rate experiment](RATE.md#run-locally) outputs first. The source directory must contain the original quantized archive, its local target and plan, both control checkpoints, their reports and the baseline reply file. The teacher downloader verifies three pinned SHA-256 hashes. The two tokenizers were byte-identical. Teacher weights and token caches stay local.

```powershell
.\build.ps1
.\tools\fetch-teacher.ps1
$env:PYTHONPATH = (Resolve-Path build/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
python tools/transfer.py --source out/rate --dir out/transfer
python tools/transfer_report.py --source out/rate --dir out/transfer
python tools/transfer_replies.py --source out/rate --dir out/transfer
```

Use a fresh output directory. The native branch can also be run with `rate --donor path/to/model.safetensors`. Each ZIP needs its own extracted folder. Use `recover --mode rate --dir folder` for the donor version or add `--distilled 1` for the larger teacher or combined version. The CUDA executable expands either archive into a BF16 checkpoint. The ZIP size measures disk storage. The tokenizer, configuration and executable are separate.
