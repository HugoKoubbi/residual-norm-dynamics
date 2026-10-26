# Embedding vectors: norms and isotropy

The input of every network is the embedding of its tokens: one vector e per token of the vocabulary, the rows of the embedding matrix. This page looks at all of them, for the 20 models, directly from the weights (no text, no forward pass). Two questions:

- **Do all tokens have vectors of the same length?**
- **Do the vectors point in all directions equally (isotropy),** or do they share a direction and live in a few dimensions?

Only the rows of the real vocabulary are used. Some matrices have extra rows that no token uses (padding to a round size: Qwen2.5, Qwen3, Qwen3.5); they are shown in red in the first figure. 3 models have a separate output embedding (W_U ≠ W_Eᵀ), analysed too.

**Which tokens have small norms, and why:** see [small_norms.md](small_norms.md). In short, they are tokens the tokenizer never produces (Thai words in Qwen2.5 and Qwen3), reserved or byte tokens (Mistral) and rare tokens. Whether the norms reflect how much each language was trained: see [language_exposure.md](language_exposure.md).

> ### Main findings
>
> 1. **The norms are concentrated around a typical value, but less than random vectors would be.** The spread of the norms (standard deviation / mean) is at most 20% in 18 of 20 models (10–35% over all models). Random Gaussian vectors of the same dimension would give 1.1–2.9%: the trained norms are 4–22 times more spread. A few tokens have a (nearly) zero vector in Qwen2.5 7.6B, Qwen3.5 9B, Mistral 7.2B, probably tokens never seen in training.
> 2. **The directions are not isotropic.** The mean cosine between two embedding vectors is 0.01–0.45, not 0: the vectors share a common direction, strongly in SmolLM2 135M, SmolLM3 3.1B, GPT-2 355M, hardly in Qwen2.5 7.6B, Qwen3.5 9B, Mistral 7.2B.
> 3. **They use only part of the space.** The effective number of directions is 1–80% of the dimension, against 89–100% for an isotropic cloud of the same size.
> 4. **Larger models have a weaker shared direction, but not more effective directions.** Within a family, the largest model has a smaller mean cosine than the smallest in 5 of 5 families. Its effective number of directions is higher in only 2 of 5 (SmolLM2, Qwen3.5).
> 5. **Separate output embeddings are less isotropic than the input ones.** They have fewer effective directions in 3 of 3 models.

## The quantities, in plain words

| Name | Definition | Isotropic cloud |
| --- | --- | --- |
| norm | ‖e‖, the Euclidean length of a token's vector | — |
| spread | standard deviation of the norms / their mean | — (0 = all the same length) |
| mean cosine | average of the cosine between the vectors of two different tokens, over all pairs | 0 |
| effective number of directions | (Σλ)²/Σλ² for the variances λ of the cloud along its principal directions (mean removed), divided by d | ≈ 1/(1 + d/V), close to 1 |
| top direction | share of the total variance along the first principal direction | ≈ 1/d |

## 1. The norm of every token

![norms](figures/norm_by_token.png)

**How to read it.**

- **One panel per model; one dot per token.** The x-axis is the token's id in the tokenizer and the y-axis is the norm of its embedding vector.
- **The black line** is the running median.
- **Red dots,** after the last token, are unused padding rows.
- **In the corner:** the spread, and the number of tokens with a (nearly) zero vector.
- **What the id means.** In these BPE tokenizers the id roughly follows the order in which tokens were created when the tokenizer was built: early ids are bytes and frequent pieces, late ids rarer and longer pieces.

**What we see.**

- **A thin band.** In most models, nearly all tokens have nearly the same norm (spread 10–20% in 18 models).
- **The exceptions** (spread above 20%) are SmolLM3 3.1B (35%), Qwen2.5 7.6B (25%).
- **Isolated low dots** are probably tokens whose vector stayed near its initial value: tokens that never or rarely occur in the training data (reserved, control or malformed tokens).
- **A flat line at the bottom** of the Qwen panels: in Qwen2.5 494M, Qwen2.5 1.5B, Qwen2.5 3.1B, Qwen3 596M, Qwen3 1.7B, Qwen3 4B, Qwen3.5 752M, Qwen3.5 1.9B, Qwen3.5 4.2B, 131–3092 tokens have exactly the norm of the unused padding rows (within 0.5%). These rows were probably never updated in training: tokens absent from the training data, mostly near the end of the vocabulary.
- **Zero vectors.** Qwen2.5 7.6B (2378 tokens), Qwen3.5 9B (27 tokens), Mistral 7.2B (922 tokens) have tokens with a (nearly) zero vector; these models probably set unused rows to zero.

## 2. How concentrated are the norms?

![distribution](figures/norm_distribution.png)

**How to read it.** For each model, the histogram of the norms divided by that model's median norm, so that models of different scales can be compared. A narrow peak at 1 means a thin shell.

**What we see.**

- **A single peak, with a short tail.** The longest vector is at most 2.4 times the median norm, except in SmolLM3 (4.5 times, with 4,073 tokens above twice the median). The peak is wider than for random vectors (section 1).
- **Wide or skewed peaks** are the models with a large spread in section 1.

## 3. Are the directions isotropic?

![isotropy](figures/isotropy.png)

**How to read it.**

- **One row per model;** blue circles are the input embedding, orange squares the separate output embedding.
- **Left:** the mean cosine between two tokens' vectors. 0 means no shared direction.
- **Middle:** the effective number of directions as a fraction of the dimension. The grey tick is what random isotropic vectors would give.
- **Right:** the share of the variance carried by the single most important direction.

**What we see.**

- **A shared direction in most models.** The mean cosine is 0.01–0.45, nearly equal to the share of the energy along the mean vector (0.01–0.45). The vectors are spread around a common offset.
- **Far from the isotropic tick.** The effective dimension is 1–80% of d. The top direction alone carries 0.4–25.3% of the variance (an isotropic cloud: 0.02–0.17%).
- **SmolLM3 is extreme.** It has an effective dimension of 0.6% of d, and its top direction carries 25% of the variance.
- **The weakest shared direction** is in Qwen2.5 7.6B, Qwen3.5 9B, Mistral 7.2B (mean cosine 0.010–0.023).

## 4. The spectrum

![spectrum](figures/spectrum.png)

**How to read it.**

- **The curve.** For each model, the variance of the cloud along each principal direction, sorted from the largest, divided by the mean variance. The x-axis is the rank of the direction divided by d, on a log scale.
- **Reference.** A perfectly isotropic cloud would be the dotted flat line at 1.

**What we see.**

- **A few dominant directions.** Every curve starts well above 1: a few directions carry much more variance than average.
- **A long tail.** The curves then fall below 1 for the last directions, which carry little variance.
- **Output embeddings are steeper.** The dashed curves (separate output embeddings) are steeper than the solid ones (input embeddings).

## Link with the rest of the project

- **These vectors are layer 0 of the residual stream.** In every model except GPT-2, which adds a position vector, they are exactly the vectors measured at layer 0 on the other pages.
- **The shared direction is already present.** The mean cosine at the input of [collapse/](../collapse/README.md) (section 2) is measured over the tokens of real texts, so frequent tokens count more; here every vocabulary token counts once. Both show a common direction before any block has run.
- **Input and output share a matrix in most models.** When the output embedding is the transposed input embedding (all but three models), the anisotropy seen here also shapes the logit lens of [certainty/](../certainty/README.md) and [logit_ranks/](../logit_ranks/README.md). That is why layer 0 reads back the current token.

## Per model

| Model | matrix | V | d | median norm | spread | ≈ 0 vectors | padding rows | mean cosine | effective directions / d | isotropic value | top direction |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 124M | input | 50,257 | 768 | 3.947 | 11% | 0 | 0 | 0.268 | 0.56 | 0.98 | 1.8% |
| GPT-2 355M | input | 50,257 | 1024 | 3.668 | 11% | 0 | 0 | 0.308 | 0.55 | 0.98 | 1.6% |
| GPT-2 774M | input | 50,257 | 1280 | 2.041 | 13% | 0 | 0 | 0.082 | 0.37 | 0.98 | 2.3% |
| GPT-2 1.6B | input | 50,257 | 1600 | 1.916 | 12% | 0 | 0 | 0.079 | 0.37 | 0.97 | 2.0% |
| SmolLM2 135M | input | 49,152 | 576 | 3.131 | 18% | 0 | 0 | 0.448 | 0.12 | 0.99 | 11.1% |
| SmolLM2 362M | input | 49,152 | 960 | 3.608 | 15% | 0 | 0 | 0.257 | 0.23 | 0.98 | 5.6% |
| SmolLM2 1.7B | input | 49,152 | 2048 | 3.050 | 14% | 0 | 0 | 0.069 | 0.32 | 0.96 | 2.8% |
| SmolLM3 3.1B | input | 128,256 | 2048 | 6.418 | 35% | 0 | 0 | 0.438 | 0.01 | 0.98 | 25.3% |
| Qwen2.5 494M | input | 151,665 | 896 | 0.461 | 13% | 0 | 271 | 0.154 | 0.50 | 0.99 | 3.2% |
| Qwen2.5 1.5B | input | 151,665 | 1536 | 1.032 | 14% | 0 | 271 | 0.107 | 0.66 | 0.99 | 1.5% |
| Qwen2.5 3.1B | input | 151,665 | 2048 | 1.117 | 15% | 0 | 271 | 0.079 | 0.69 | 0.99 | 1.2% |
| Qwen2.5 7.6B | input | 151,665 | 3584 | 0.860 | 25% | 2378 | 399 | 0.010 | 0.28 | 0.98 | 1.2% |
| Qwen2.5 7.6B | output | 151,665 | 3584 | 0.701 | 17% | 0 | 399 | 0.076 | 0.23 | 0.98 | 3.0% |
| Qwen3 596M | input | 151,669 | 1024 | 0.968 | 14% | 0 | 267 | 0.100 | 0.80 | 0.99 | 1.1% |
| Qwen3 1.7B | input | 151,669 | 2048 | 1.623 | 17% | 0 | 267 | 0.052 | 0.74 | 0.99 | 0.9% |
| Qwen3 4B | input | 151,669 | 2560 | 1.162 | 16% | 0 | 267 | 0.085 | 0.73 | 0.98 | 0.8% |
| Qwen3.5 752M | input | 248,077 | 1024 | 0.627 | 10% | 0 | 243 | 0.193 | 0.57 | 1.00 | 2.5% |
| Qwen3.5 1.9B | input | 248,077 | 2048 | 0.676 | 10% | 0 | 243 | 0.185 | 0.34 | 0.99 | 3.0% |
| Qwen3.5 4.2B | input | 248,077 | 2560 | 0.657 | 10% | 0 | 243 | 0.141 | 0.34 | 0.99 | 2.6% |
| Qwen3.5 9B | input | 248,077 | 4096 | 0.889 | 15% | 27 | 243 | 0.012 | 0.75 | 0.98 | 0.4% |
| Qwen3.5 9B | output | 248,077 | 4096 | 0.988 | 12% | 0 | 243 | 0.082 | 0.52 | 0.98 | 1.3% |
| Mistral 7.2B | input | 32,768 | 4096 | 0.174 | 20% | 922 | 0 | 0.023 | 0.45 | 0.89 | 0.7% |
| Mistral 7.2B | output | 32,768 | 4096 | 0.266 | 12% | 0 | 0 | 0.100 | 0.19 | 0.89 | 3.1% |

## Caveats

- **Isotropy is measured by second moments only.** These are the mean and the covariance. A cloud can have a flat covariance and still be clustered.
- **Euclidean norms are not what the model reads.** The first block reads e through a normalisation with learned gains, so the effective geometry seen by the first block is rescaled per coordinate.
- **The vocabulary is not the text.** Statistics weight every token of the vocabulary equally, rare or not.

## Data and reproduction

- `summary.csv` has one row per model and matrix.
- Raw arrays (local, not versioned): `runs/20261024-123824_embeddings_cdad8e/*.npz`, which holds every norm and the eigenvalues of both covariances.
- **To reproduce:** run `prenorm-embeddings`. It reads the weights only; all 20 models take about 3 minutes and under 3 GB of memory.
