# Run 20261002-181031_ref_smollm2_de5a7d

## Final/initial amplification and numerical status

| Model | Norm | L | d | median RMS first → final | amp. median | amp. p95 | numerical status | first failure |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| [HuggingFaceTB/SmolLM2-1.7B](models/HuggingFaceTB__SmolLM2-1.7B/report.md) | RMSNorm | 24 | 2048 | 0.0612 → 48.9 | 800 | 1.09e+03 | valid | — |
| [HuggingFaceTB/SmolLM2-135M](models/HuggingFaceTB__SmolLM2-135M/report.md) | RMSNorm | 30 | 576 | 0.111 → 37.8 | 343 | 468 | valid | — |
| [HuggingFaceTB/SmolLM2-360M](models/HuggingFaceTB__SmolLM2-360M/report.md) | RMSNorm | 32 | 960 | 0.107 → 48.9 | 455 | 614 | valid | — |

Cross-model figure: [cross_model_rms](figures/cross_model_rms.png). Models differ in width, training, tokenizer and architecture at once; comparisons are descriptive.
