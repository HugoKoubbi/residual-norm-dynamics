# Run 20261002-180817_ref_gpt2_2eedfe

## Final/initial amplification and numerical status

| Model | Norm | L | d | median RMS first → final | amp. median | amp. p95 | numerical status | first failure |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| [openai-community/gpt2](models/openai-community__gpt2/report.md) | LayerNorm | 12 | 768 | 0.168 → 16.7 | 99.4 | 126 | valid | — |
| [openai-community/gpt2-large](models/openai-community__gpt2-large/report.md) | LayerNorm | 36 | 1280 | 0.0513 → 11.2 | 222 | 314 | valid | — |
| [openai-community/gpt2-medium](models/openai-community__gpt2-medium/report.md) | LayerNorm | 24 | 1024 | 0.0957 → 28.6 | 303 | 414 | valid | — |
| [openai-community/gpt2-xl](models/openai-community__gpt2-xl/report.md) | LayerNorm | 48 | 1600 | 0.0374 → 16.6 | 487 | 1.32e+03 | valid | — |

Cross-model figure: [cross_model_rms](figures/cross_model_rms.png). Models differ in width, training, tokenizer and architecture at once; comparisons are descriptive.
