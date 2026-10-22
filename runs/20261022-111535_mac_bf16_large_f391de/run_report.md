# Run 20261022-111535_mac_bf16_large_f391de

## Final/initial amplification and numerical status

| Model | Norm | L | d | median RMS first → final | amp. median | amp. p95 | numerical status | first failure |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| [Qwen/Qwen2.5-7B](models/Qwen__Qwen2.5-7B/report.md) | RMSNorm | 28 | 3584 | 0.0158 → 10.1 | 651 | 1.03e+03 | valid | — |
| [Qwen/Qwen3.5-9B-Base](models/Qwen__Qwen3.5-9B-Base/report.md) | RMSNorm (1 + weight) | 32 | 4096 | 0.0134 → 4.39 | 336 | 522 | valid | — |
| [mistralai/Mistral-7B-v0.3](models/mistralai__Mistral-7B-v0.3/report.md) | RMSNorm | 32 | 4096 | 0.00221 → 0.545 | 259 | 446 | valid | — |

Cross-model figure: [cross_model_rms](figures/cross_model_rms.png). Models differ in width, training, tokenizer and architecture at once; comparisons are descriptive.
