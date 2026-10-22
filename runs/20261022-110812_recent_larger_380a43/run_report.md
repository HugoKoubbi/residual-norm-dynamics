# Run 20261022-110812_recent_larger_380a43

## Final/initial amplification and numerical status

| Model | Norm | L | d | median RMS first → final | amp. median | amp. p95 | numerical status | first failure |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| [HuggingFaceTB/SmolLM3-3B-Base](models/HuggingFaceTB__SmolLM3-3B-Base/report.md) | RMSNorm | 36 | 2048 | 0.117 → 1.13 | 9.6 | 14.2 | valid | — |
| [Qwen/Qwen3-1.7B-Base](models/Qwen__Qwen3-1.7B-Base/report.md) | RMSNorm | 28 | 2048 | 0.033 → 78.1 | 2.4e+03 | 3.23e+03 | valid | — |

Cross-model figure: [cross_model_rms](figures/cross_model_rms.png). Models differ in width, training, tokenizer and architecture at once; comparisons are descriptive.
