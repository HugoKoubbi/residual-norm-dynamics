# Run 20261002-184102_ref_qwen3_6ee6e3

## Final/initial amplification and numerical status

| Model | Norm | L | d | median RMS first → final | amp. median | amp. p95 | numerical status | first failure |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| [Qwen/Qwen3-0.6B-Base](models/Qwen__Qwen3-0.6B-Base/report.md) | RMSNorm | 28 | 1024 | 0.0275 → 18.9 | 702 | 946 | valid | — |
| [Qwen/Qwen3-1.7B-Base](models/Qwen__Qwen3-1.7B-Base/report.md) | RMSNorm | 28 | 2048 | 0.033 → 78.1 | 2.4e+03 | 3.23e+03 | valid | — |
| [Qwen/Qwen3-4B-Base](models/Qwen__Qwen3-4B-Base/report.md) | RMSNorm | 36 | 2560 | 0.0208 → 14.1 | 680 | 959 | valid | — |

Cross-model figure: [cross_model_rms](figures/cross_model_rms.png). Models differ in width, training, tokenizer and architecture at once; comparisons are descriptive.
