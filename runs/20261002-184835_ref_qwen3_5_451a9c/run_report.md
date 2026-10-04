# Run 20261002-184835_ref_qwen3_5_451a9c

## Final/initial amplification and numerical status

| Model | Norm | L | d | median RMS first → final | amp. median | amp. p95 | numerical status | first failure |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| [Qwen/Qwen3.5-0.8B-Base](models/Qwen__Qwen3.5-0.8B-Base/report.md) | RMSNorm (1 + weight) | 24 | 1024 | 0.0203 → 0.415 | 20.4 | 25.6 | valid | — |
| [Qwen/Qwen3.5-2B-Base](models/Qwen__Qwen3.5-2B-Base/report.md) | RMSNorm (1 + weight) | 24 | 2048 | 0.0148 → 0.984 | 65.6 | 83 | valid | — |
| [Qwen/Qwen3.5-4B-Base](models/Qwen__Qwen3.5-4B-Base/report.md) | RMSNorm (1 + weight) | 32 | 2560 | 0.0132 → 1.49 | 112 | 143 | valid | — |

Cross-model figure: [cross_model_rms](figures/cross_model_rms.png). Models differ in width, training, tokenizer and architecture at once; comparisons are descriptive.
