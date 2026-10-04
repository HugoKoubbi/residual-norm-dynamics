# Run 20261002-181241_ref_qwen2_5_c97ec6

## Final/initial amplification and numerical status

| Model | Norm | L | d | median RMS first → final | amp. median | amp. p95 | numerical status | first failure |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| [Qwen/Qwen2.5-0.5B](models/Qwen__Qwen2.5-0.5B/report.md) | RMSNorm | 24 | 896 | 0.0146 → 2.67 | 184 | 233 | valid | — |
| [Qwen/Qwen2.5-1.5B](models/Qwen__Qwen2.5-1.5B/report.md) | RMSNorm | 28 | 1536 | 0.0246 → 7.78 | 326 | 442 | valid | — |
| [Qwen/Qwen2.5-3B](models/Qwen__Qwen2.5-3B/report.md) | RMSNorm | 36 | 2048 | 0.0231 → 10.4 | 463 | 634 | valid | — |

Cross-model figure: [cross_model_rms](figures/cross_model_rms.png). Models differ in width, training, tokenizer and architecture at once; comparisons are descriptive.
