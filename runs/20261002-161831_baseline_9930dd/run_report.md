# Run 20261002-161831_baseline_9930dd

## Final/initial amplification and numerical status

| Model | Norm | L | d | median RMS first → final | amp. median | amp. p95 | numerical status | first failure |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| [HuggingFaceTB/SmolLM2-135M](models/HuggingFaceTB__SmolLM2-135M/report.md) | RMSNorm | 30 | 576 | 0.111 → 37.8 | 343 | 468 | valid | — |
| [Qwen/Qwen2.5-0.5B](models/Qwen__Qwen2.5-0.5B/report.md) | RMSNorm | 24 | 896 | 0.0146 → 2.67 | 184 | 233 | valid | — |
| [Qwen/Qwen3-0.6B-Base](models/Qwen__Qwen3-0.6B-Base/report.md) | RMSNorm | 28 | 1024 | 0.0275 → 18.9 | 702 | 946 | valid | — |
| [openai-community/gpt2](models/openai-community__gpt2/report.md) | LayerNorm | 12 | 768 | 0.168 → 16.7 | 99.4 | 126 | valid | — |

Cross-model figure: [cross_model_rms](figures/cross_model_rms.png). Models differ in width, training, tokenizer and architecture at once; comparisons are descriptive.
