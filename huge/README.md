# The huge tokens

In 16 of the 20 models a few tokens have a norm tens to hundreds of times larger than the others. They dominate means and variances, which is why [stat/](../stat/README.md) uses medians and [spread/](../spread/README.md) and [prompts/](../prompts/README.md) set position 0 aside and report results without them. The literature calls them **massive activations** (Sun et al., 2024) and links them to **attention sinks** (Xiao et al., 2024). This page is a small statistical study of them, from the saved per-token norms of the 64 WikiText texts (and of the five other corpora of [corpora/](../corpora/README.md)), followed by a comparison with the literature.

**Definitions.** At every sublayer input we divide each token's norm by the median norm of the tokens at positions ≥ 1. A token is **huge** if this ratio exceeds 10 at some middle layer (every block input except the embedding output and the last), as in spread/ and prompts/, but **position 0 is included here**. A huge token is **persistent** if it is huge at ≥ 50% of the middle layers and **transient** otherwise. Texts are fed without a BOS token (`add_special_tokens=False`, as in all experiments of this repository), so position 0 holds the first word of the text.

> ### Main findings
>
> 1. **One persistent huge token per text.** 16 models have persistent huge tokens. In 1,022 of their 1,024 texts there is exactly one (the exceptions: Qwen3 4B: 2 texts with 2). Its norm is 27–799 times the median token. The huge tokens carry 9–53% of the sum of the norms of all the tokens of a layer (median over the middle layers; 53% in Qwen2.5 1.5B, whose texts have 177 tokens on average).
> 2. **It is usually the first token:** in every text, in 13 of these 16 models. Otherwise a nearby token takes the role:
>    - **Qwen2.5 3.1B:** the second token, in the 2 texts that start with “A” or “An” (the first token is huge only briefly);
>    - **Qwen2.5 7.6B:** the second token, in the 12 texts that start with “The” (the first token is then not huge at all);
>    - **Mistral 7.2B:** in every text, the first short function word or delimiter (“␣” (13), “in” (12), “of” (11), “on” (7), “to” (4), “and” (4); ␣ is the space before a number), at positions 1–21; its first token is huge only up to block 6. Sun et al. (2024) put Mistral-7B among the models whose massive activations sit on the starting token, on delimiters and on “word tokens with weak semantics”.
> 3. **None in Qwen3.5.** No token of the four Qwen3.5 models exceeds 6× the median (the first token: at most 6×). Qwen3.5 has a gate on the attention output (`attn_output_gate: true` in its configuration), which the Qwen team reports removes massive activations and attention sinks (Qiu et al., 2025). Qwen3.5 also replaces 3 of 4 attention layers by linear attention (Gated DeltaNet), so the two causes cannot be separated here.
> 4. **Made by an MLP, early.** For every one of the 1,412 huge tokens of the 16 models, the largest one-sublayer increase of the ratio is across an MLP; no attention sublayer multiplies the ratio of a huge token by more than 2.3. For the persistent token, that one MLP multiplies the ratio by ×3–223 and makes 37–100% of its whole rise (log scale). The token becomes huge in block 0–11 (0 = first; within the first 4 blocks in 12 of 16 models).
> 5. **A fixed norm that the other tokens catch up with.** From its peak to the end of its plateau, the persistent token's own norm changes by ×0.44–1.21 (within ±25% in 14 of 16 models), while the median token grows ×2.8–71.4. Its ratio to the median therefore falls 3–72-fold with depth, because the others grow, not because it shrinks. Only in the last blocks is it removed: its own norm is divided by 4–48, it falls below 10× at relative depth 0.80–0.98 and reaches the final norm at 0.2–2.6 times the median, an ordinary size.
> 6. **Nearly the same size in every text.** In 12 of 15 models, the norm of the huge first token varies by 0.7–4.4% across texts (standard deviation / mean), against 8–14% for ordinary tokens at the same layers. Together with finding 5, this is the bias-like behaviour described by Sun et al. (2024). In the other 3, the size depends on the opening word (section 6).
> 7. **First occurrences are favoured.** For the ids that are huge at least once after position 0, a first occurrence in the text is at least 3 times more likely to be huge than a repeat in 5 of 7 models. In SmolLM2 135M, Qwen2.5 7.6B, Mistral 7.2B, no repeat is ever huge.
> 8. **The same on other kinds of text.** Outside Mistral, the number of persistent huge tokens per text stays 1.00–1.06 on all six corpora. Mistral's moves to the first delimiters of each kind of text: 1.00–2.00 per text (section 7).

## 1. Census: which tokens are huge

![census](figures/huge_census.png)

**How to read it.**

- **Rows.** One row per model, grouped by family, smallest first.
- **Points.** Every point is one token of the 64 WikiText texts. Its x value is the largest ratio of its norm to the median norm, over the middle layers (log scale). Grey points are a random sample of the ordinary tokens (plus all ordinary tokens above 3×).
- **Colors and markers.** Purple circles: the first token, persistently huge. Amber diamonds: a later token, persistently huge. Green triangles: transient huge tokens (pointing down at position 0, up later).
- **Dashed line.** The threshold 10×.
- **Right.** How many huge tokens of each kind the 64 texts contain.

**What we see.**

- **A separate class, not a tail.** In every model with persistent huge tokens, the smallest of them is 3–305 times larger than the largest ordinary token (median over models 24). The threshold 10× does not matter for them.
- **Some transient tokens are a tail.** In SmolLM2 135M and SmolLM2 362M they reach 12–18× at most, just above the threshold; another threshold would change their count.
- **GPT-2 is milder.** Its huge first token is 27–42× the median, against 120–799× in the other families.
- **None in Qwen3.5** (Qwen3.5 752M, 1.9B, 4.2B, 9B): every token stays below 6×.

## 2. Through depth

![depth](figures/huge_depth.png)

**How to read it.**

- **Panels.** One per family; one color per model.
- **Solid lines.** For each model, the ratio norm / median for the persistent huge token of each text, median over the 64 texts. For Qwen3.5, which has none, the first token.
- **Dotted lines.** The same for the transient huge tokens (SmolLM2 135M: later tokens; SmolLM2 362M: later tokens; SmolLM2 1.7B: later tokens; Qwen2.5 3.1B: the first token and later tokens; Qwen3 4B: later tokens; Mistral 7.2B: the first token).
- **x axis.** Every sublayer input, before each attention (or mixer) and before each MLP. A vertical step therefore shows which sublayer made the change. Log y scale; dashed line at the threshold.

**What we see.**

- **Sudden onset.** The persistent token rises from about the median to tens or hundreds of times the median within a few sublayers, and crosses 10× in block 0–11 (relative depth 0.03–0.40). The late ones are GPT-2 774M (block 8), GPT-2 1.6B (block 8), SmolLM2 135M (block 11), Qwen3 4B (block 6).
- **Gradual in GPT-2 124M, GPT-2 774M, Mistral 7.2B:** there the largest single step makes less than half of the rise.
- **Then a slow decline of the ratio**, and a fall below 10× at relative depth 0.80–0.98 (section 3 shows why it declines).
- **Transient tokens live in two places.** In SmolLM2 they are huge early (from relative depth 0.08–0.12 to 0.12–0.31) and then fall back to ordinary. In Qwen2.5 3.1B they appear only near the end (0.86 to 0.92).
- **Mistral hands over.** Its first token is huge only up to block 6 (dotted). The function word that is persistently huge (solid) is huge from block 0 to 2 blocks before the end.

## 3. A fixed norm, and the other tokens catch up

![absolute](figures/huge_absolute.png)

**How to read it.**

- **Solid lines.** The norm ‖x‖ of the persistent huge token of each text, median over the 64 texts.
- **Dashed lines.** The median norm of the tokens at positions ≥ 1, the curve of stat/. Same color = same model; log scale. The ratio of solid to dashed is the curve of section 2.

**What we see.**

- **The huge token barely changes.** From the peak of its ratio to the end of its plateau, its own norm changes by ×0.44–1.21; within ±25% in 14 of 16 models (the exceptions: SmolLM2 1.7B ×0.58, SmolLM3 3.1B ×0.44).
- **The other tokens grow ×2.8–71.4 over the same layers**, as described in stat/. The ratio falls 3–72-fold: the bulk of the tokens grows towards a fixed huge norm.
- **Removed at the end.** In the last blocks its own norm is divided by 4–48; at the input of the final norm it is 0.2–2.6 times the median, like an ordinary token.
- **This matches the literature:** massive activations “remain nearly constant values” across the middle layers (Sun et al., 2024), and the super activation “persists throughout the model at exactly the same magnitude” (Yu et al., 2024).

## 4. Which sublayer makes them

![sublayer](figures/huge_sublayer.png)

**How to read it.**

- **Rows.** The models with a persistent huge token.
- **Bars.** Following the ratio norm / median of the persistent token across every sublayer, the largest factor by which one MLP (orange) and one attention or mixer sublayer (blue) multiply it. Median over the texts; log scale.
- **Labels.** The factor, and the block (0 = first) where the largest increase happens.

**What we see.**

- **Always an MLP.** The MLP bar is ×3–223; the attention bar ×0.99–1.66. Over all 1,412 huge tokens, persistent or transient, the largest increase is across an MLP every time (1,412 of 1,412).
- **Consistent with the super weight.** Yu et al. (2024) trace massive activations to one large weight in the down-projection of an early MLP (`layers[1].mlp.down_proj` for Mistral-7B v0.1 and Llama-2-7B, `layers[2]` for Llama-7B). Here, in Mistral-7B v0.3 (a later release than the one they studied), the largest increase of the persistent token is in the MLP of block 0, and that of the first token in block 1. We do not see weights or single coordinates, only norms.

## 5. Which later tokens become huge

![tokens](figures/huge_which_tokens.png)

**How to read it.**

- **Left.** For the token ids that are huge at least once after position 0: the share of their occurrences that are huge, when the occurrence is the first of that id in its text (blue) or a repeat (grey). The labels give the number of occurrences.
- **Right.** The positions of these huge tokens in their texts (log scale). Amber: persistent; green: transient.

**What we see.**

- **The tokens** (count over the 64 texts; ␣ is a space token):
    - **SmolLM2 135M:** “the” (29), “␣” (19).
    - **SmolLM2 362M:** “the” (16), “␣” (15).
    - **SmolLM2 1.7B:** “the” (144), “␣” (21), “of” (3), “'” (2), “,” (2), “was” (2).
    - **Qwen2.5 3.1B:** “1” (18), “2” (9), “␣” (3), “number” (3), “rather” (2), “0” (2).
    - **Qwen2.5 7.6B:** “ships” (1), “United” (1), “U” (1), “transfer” (1), “Second” (1), “Light” (1).
    - **Qwen3 4B:** “␣” (2), “soon” (1), “2” (1).
    - **Mistral 7.2B:** “␣” (13), “in” (12), “of” (11), “on” (7), “to” (4), “and” (4).
- **First occurrences.** A huge later token is the first occurrence of its id in its text in 25–100% of cases. For the same ids, P(huge | first occurrence) = 1–42% against P(huge | repeat) = 0.0–4.7%.
- **Positions.** Persistent later tokens: Qwen2.5 3.1B at position 1; Qwen2.5 7.6B at position 1; Qwen3 4B at positions 205–352; Mistral 7.2B at positions 1–21. Transient later tokens: median position 7 (SmolLM2 135M); 68 (SmolLM2 362M); 22 (SmolLM2 1.7B); 43 (Qwen2.5 3.1B); 118 (Qwen3 4B).
- **Numbers in Qwen2.5 3.1B.** Its transient tokens are mostly digits (“1”, “2”), late in depth. Sun et al. note that numeric tokens can carry massive activations “only in certain contexts, e.g., dates and years”.

## 6. Is the size the same in every text?

![constancy](figures/huge_constancy.png)

**How to read it.**

- **Rows.** The models whose first token is persistently huge.
- **Purple.** How much the norm of the huge first token varies across the 64 texts: standard deviation / mean, at the same layer, median over the layers where it is huge.
- **Grey.** The same for the ordinary tokens.

**What we see.**

- **Almost constant.** In 12 of 15 models the huge first token varies by 0.7–4.4% across texts, 2–16 times less than ordinary tokens.
- **What this tests.** With causal attention the representation at position 0 depends only on the first token itself, never on the rest of the text. The spread therefore measures how much the size depends on which word opens the text, and the answer is: little.
- **The exceptions** depend on the opening word: SmolLM2 362M (8%): smallest after “The” (165×), “Cl” (191×), largest after “Upon” (220×), “Series” (223×); Qwen2.5 3.1B (10%): smallest after “Lim” (105×), “Shot” (106×), largest after “However” (132×), “The” (146×); Qwen3 4B (15%): smallest after “T” (134×), “O” (138×), largest after “Series” (231×), “Traditional” (231×).

## 7. Other kinds of text

![corpora](figures/huge_corpora.png)

**How to read it.**

- **Rows.** The models with huge tokens; **columns** the six corpora of corpora/.
- **Cells.** The mean number of huge tokens per text (left: persistent; right: transient).

**What we see.**

- **One per text, whatever the text** for all models except Mistral (1.00–1.06).
- **Mistral follows the delimiters.** Its persistent huge tokens per text, and the most frequent ones (count over the 64 texts): WikiText (English) 1.00 (“␣” 13, “in” 12, “of” 11); WikiText-fr (French) 1.56 (“↵” 36, “,” 35, “.” 11); Python code 1.58 (“↵” 64, “:” 13, “_” 12); Children's stories 2.00 (“↵” 64, “,” 51, “.” 8); Instructions 2.00 (“:” 64, “↵” 64); Shuffled WikiText 1.00 (“␣” 14, “to” 10, “and” 9).
- **SmolLM2 1.7B's transient tokens depend on the text:** WikiText (English) 2.9, WikiText-fr (French) 1.7, Python code 2.7, Children's stories 3.8, Instructions 3.3, Shuffled WikiText 2.0 per text.

## 8. What the literature says, and what we see

| Published finding | Here |
|---|---|
| Massive activations “emerge suddenly after a single layer of computation, and diminish at the last few layers” (Sun et al., 2024). | Yes: above 10× from block 0–11, mostly in one MLP step, until relative depth 0.80–0.98. In between the token's norm is nearly fixed and its ratio to the median falls as the other tokens grow. |
| They sit on the starting token, on the first “strong” delimiter (“.” or “\n”), or also on delimiters and “word tokens with weak semantics (such as ‘and’, ‘from’, ‘of’)”, depending on the model; Mistral-7B is in the last group (Sun et al., 2024). | The first token in 13 of 16 models; in Mistral, the first function word or delimiter. Without BOS, Mistral's first word is huge only briefly. |
| GPT-2: “starting token only” (Sun et al., 2024). | Yes, and only 27–42× the median. |
| Their values “largely stay constant regardless of the input”; they act as bias terms (Sun et al., 2024). | The norm varies by 0.7–4.4% across texts in 12 of 15 models. We see norms only, not the coordinates. |
| Numeric tokens carry them “only in certain contexts, e.g., dates and years” (Sun et al., 2024). | Qwen2.5 3.1B: transient huge digits, late in depth. |
| A single “super weight” in `mlp.down_proj` of an early layer creates a “super activation” that persists through the model (Yu et al., 2024). | The jump is always across an MLP, in an early block for most models. |
| The attention sink is on the first token, “not necessary to be a BOS token” (Gu et al., 2025). | Without BOS, the first word carries the huge norm in 13 of 16 models. Qwen2.5 3.1B passes over a first “A” or “An” and uses the second token. Qwen2.5 7.6B passes over a first “The” and uses the second token. |
| A sigmoid gate after attention removes massive activations and the attention sink; with it the first token's share of attention falls from 46.7% to 4.8% on average (Qiu et al., 2025). | Qwen3.5, which has this gate, has no huge token. |
| Vision transformers have “high-norm tokens appearing during inference primarily in low-informative background areas of images, that are repurposed for internal computations” (Darcet et al., 2024). | The later huge tokens here are low-information tokens too: function words, delimiters, spaces, digits. |

**Why models do this (from the literature, not tested here).**

- **No-op attention.** Softmax attention must put its weight somewhere. A head that should do nothing puts it on a token whose key attracts every query and whose value is small. A huge, nearly constant token makes such a key possible (Xiao et al., 2024; Bondarenko et al., 2023; Sun et al., 2024; Gu et al., 2025). Guo et al. (2024) find heads that switch between this dormant mode and an active one depending on the input.
- **Removing the need removes them.** Explicit attention biases (Sun et al., 2024), clipped softmax or gated attention (Bondarenko et al., 2023; Qiu et al., 2025), or sigmoid attention without normalisation (Gu et al., 2025) remove massive activations in models trained from scratch.
- **Over-mixing.** Barbero et al. (2025) argue that sinks let deep models keep heads idle, which limits the mixing of tokens that would otherwise make representations collapse.
- **Related but different: outlier features.** Dettmers et al. (2022) found a few hidden dimensions with large values across many tokens, from about 6.7B parameters. Massive activations are much larger and sit on a few tokens. Both matter for quantization, and An et al. (2025) relate activation, weight and attention outliers to the softmax.

## Caveats

- **Norms only.** The saved arrays hold the norm of each token at each site, not its coordinates or the attention weights. We cannot check that the huge norm sits in one or two fixed dimensions (Sun et al.), nor that attention concentrates on the huge tokens. A light run on a few models could check both.
- **No BOS.** All texts are fed without a BOS token. Mistral's tokenizer normally adds one, and the huge norm might then sit on it; we have not tested that. Sun et al. explain the role of the starting token by the fact that “every autoregressive training instance contains an initial token”.
- **Thresholds.** Huge = above 10×, persistent = huge at ≥ 50% of the middle layers. Persistent tokens are far from both thresholds; the count of transient tokens depends on them.
- **Qwen3.5 differs in two ways** from the other families (gated attention and linear attention). We cannot tell which removes the huge tokens.
- **64 texts per corpus, 20 models.** Counts are exact for these texts; rarer patterns can be missing.

## Data

- `huge_summary.csv`: one row per model: counts per kind, persistent huge tokens per text, size, gap to the ordinary tokens, share of the norm sum, onset and end depth, MLP and attention factors, the block of the jump, spread across texts, P(huge | first occurrence) and P(huge | repeat), and the counts on the six corpora.
- `huge_tokens.csv`: the decoded later huge tokens and their counts, per model.
- Reproduce with `prenorm-huge` (reads the saved per-token arrays and the tokenizers; about 15 s, under 1 GB).

## References

- An, Y. et al. (2025). Systematic Outliers in Large Language Models. ICLR 2025. [arXiv:2502.06415](https://arxiv.org/abs/2502.06415)
- Barbero, F. et al. (2025). Why do LLMs attend to the first token? [arXiv:2504.02732](https://arxiv.org/abs/2504.02732)
- Bondarenko, Y., Nagel, M., Blankevoort, T. (2023). Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing. NeurIPS 2023. [arXiv:2306.12929](https://arxiv.org/abs/2306.12929)
- Darcet, T., Oquab, M., Mairal, J., Bojanowski, P. (2024). Vision Transformers Need Registers. ICLR 2024. [arXiv:2309.16588](https://arxiv.org/abs/2309.16588)
- Dettmers, T., Lewis, M., Belkada, Y., Zettlemoyer, L. (2022). LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. NeurIPS 2022. [arXiv:2208.07339](https://arxiv.org/abs/2208.07339)
- Gu, X. et al. (2025). When Attention Sink Emerges in Language Models: An Empirical View. ICLR 2025. [arXiv:2410.10781](https://arxiv.org/abs/2410.10781)
- Guo, T. et al. (2024). Active-Dormant Attention Heads: Mechanistically Demystifying Extreme-Token Phenomena in LLMs. [arXiv:2410.13835](https://arxiv.org/abs/2410.13835)
- Qiu, Z. et al. (2025). Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free. NeurIPS 2025. [arXiv:2505.06708](https://arxiv.org/abs/2505.06708)
- Sun, M., Chen, X., Kolter, J. Z., Liu, Z. (2024). Massive Activations in Large Language Models. COLM 2024. [arXiv:2402.17762](https://arxiv.org/abs/2402.17762)
- Xiao, G., Tian, Y., Chen, B., Han, S., Lewis, M. (2024). Efficient Streaming Language Models with Attention Sinks. ICLR 2024. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
- Yu, M., Wang, D., Shan, Q., Reed, C., Wan, A. (2024). The Super Weight in Large Language Models. [arXiv:2411.07191](https://arxiv.org/abs/2411.07191)
