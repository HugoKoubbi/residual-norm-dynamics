# Do embedding norms reflect how much each language was trained?

[small_norms.md](small_norms.md) found that the smallest embedding norms belong to particular kinds of tokens: Thai words in Qwen2.5 and Qwen3, reserved tokens in Mistral, rare tokens elsewhere. A natural question is whether the norm of a token measures **how much training it received**, and therefore how much compute was spent on its language.

**What cannot be done.** None of these models publishes how much text of each language it was trained on, so there is no ground truth to compare with.

**What can be done.** We measure three things on real text in 29 languages (the OPUS-100 test and validation sets, 109,327 sentence pairs English–X), and compare them with what the model cards say. Misaligned pairs, whose length ratio is more than 3 times away from their language's median (for example a whole document paired with one line), are dropped: 2673 pairs, mostly Khmer, Tamil.

1. **compute per sentence:** how many tokens each tokenizer needs for the same content;
2. **whether the norm behaves like an exposure meter:** whether frequent tokens of a language have larger norms;
3. **where it does, a per-language gap:** how much smaller a language's tokens are than English tokens of the same frequency within their language.

> ### Short answer
>
> 1. **Yes, but only in 2 of 20 models:** Qwen2.5 7.6B, Qwen3.5 9B. There the input embedding is a separate matrix, and a token's norm grows with how often it is seen. In these two models, at equal frequency within their language, the tokens of most languages have smaller norms than English ones: they were trained less.
> 2. **The ordering matches the model cards.**
>    - **Qwen2.5-7B:** Chinese is almost level with English (gap -0.02), as expected for a Chinese–English model. Every language named on its card is between -0.22 and -0.02.
>    - **The 7 largest gaps** (Amharic, Hebrew, Turkish, Polish, Persian, Greek, Ukrainian: -0.81 to -0.23) are all languages the card does not name. The boundary itself is within the uncertainty, but 4 of them (Amharic, Hebrew, Turkish, Polish) are more than 0.1 below every named language.
>    - **Qwen3.5-9B** (card: 201 languages): no gap is below -0.20.
> 3. **In the other 18 models the norm is not an exposure meter.** It does not grow with frequency, and in most of these models the tokens of other languages even have *larger* norms than English ones; GPT-2, trained on English only, is the clearest case. There, the norm says nothing reliable about compute per language.
> 4. **The untrained tokens barely appear in real text.** Tokens at the untrained floor make up at most 2.8% of the tokens of any language's text (Greek in Qwen3.5 1.9B), usually 0%. They are tokens that the tokenizer does not produce, or that are very rare.
> 5. **The clearest compute measure is the tokenizer.** The same sentence costs from 0.8× to 13.8× the tokens, hence the compute, of its English translation, depending on the language and the tokenizer (section 1).

## 1. Compute per sentence

![tokens](figures/language_tokens_per_sentence.png)

**How to read it.**

- **Rows and columns.** One row per tokenizer and one column per language.
- **Each cell** is the number of tokens needed for the sentences in that language, divided by the number of tokens of their English translations. 1 = as cheap as English; 5 = five times the tokens.
- **Why it is compute.** A model spends a fixed amount of computation per token (about 2 × its number of parameters, in operations), so this ratio is the relative compute needed to read or write the same content.
- **Why it also reflects the tokenizer's data.** A tokenizer builds its tokens from its own training text, so a language it saw little of is cut into many short pieces.

**What we see.**

- **English-centred tokenizers are expensive for other languages.**
  - **GPT-2:** Tamil needs 13.8× the tokens of English, Thai 6.0× and Russian 4.6×.
  - **SmolLM2:** similar: Thai 5.6×, Russian 3.2×.
- **SmolLM3** cuts its stated languages almost as efficiently as Qwen: French 1.5×, Russian 1.4×, Chinese 1.1×. But it stays expensive for the others: Burmese 9.5×, Khmer 7.5×.
- **Qwen3.5's tokenizer is the most even.** Across the 28 languages the median is 1.2× against 3.7× for GPT-2. Chinese (0.8×) and Japanese (0.8×) are even cheaper than English.
- **Thai in Qwen2.5 and Qwen3.** It needs only 1.8× the tokens of English, although most of the tokenizer's 1,906 unreachable tokens are Thai words ([small_norms.md](small_norms.md)). Thai text is cut into shorter pieces, which are reachable and trained.

## 2. Why the norm could count training

These models are trained with AdamW, which does two things to every row of the embedding matrix:

- **Shrinking (weight decay).** At every step, it shrinks the row slightly towards zero.
- **Updates.** It moves the row by a fixed-size step whenever the row receives a gradient.

When the input embedding is a separate matrix, a row receives a gradient only when its token appears in the training text. A token that never appears is only shrunk, and ends at zero: this is what [small_norms.md](small_norms.md) found for Qwen2.5-7B. A rarely seen token is pushed up a little at each occurrence and shrunk in between. So its norm should grow with how often it is seen, until it saturates. In that case, the norm is an **exposure meter**.

When the input and output embeddings are the same matrix, every row also acts as an output vector. It then receives a gradient at every step, from every prediction, whether or not its token appears. The norm then depends on more than how often the token is read, and need not count exposure.

## 3. Where the norm is an exposure meter

![curves](figures/language_norm_vs_frequency.png)

![meter](figures/language_meter_by_model.png)

**How to read them.**

- **Which tokens.** Each language is represented by its own tokens: those that occur almost only in that language's text.
- **First figure.** The x-axis is how frequent those tokens are within their language (per million tokens, log scale); the y-axis is their median norm, in units of the model's median norm. One line per language; English is black.
- **What an exposure meter looks like.** Lines rise from left to right, and the lines of less-trained languages are lower than English.
- **Second figure.** It summarises the same test for every model: the rank correlation between norm and frequency, for each language (small dots) and its median (large dot).

**What we see.**

- **The norm counts exposure in Qwen2.5 7.6B, Qwen3.5 9B.** The lines rise (median rank correlation +0.41–+0.51), except English in Qwen3.5 9B: it is flat, and falls for its most frequent tokens, as if saturated. At low and middle frequencies the other languages lie below English.
- **In the 18 other models, the norm does not rise with frequency** (median correlation -0.47 to +0.02). The lines fall or stay flat.
- **Other languages lie *above* English** in SmolLM2 1.7B, SmolLM2 135M, SmolLM2 362M, SmolLM3 3.1B, Qwen2.5 494M, Qwen3 596M, Qwen3.5 1.9B, Mistral 7.2B, GPT-2 774M, GPT-2 355M, GPT-2 1.6B, GPT-2 124M. In the remaining 6 models (Qwen2.5 1.5B, Qwen2.5 3.1B, Qwen3 1.7B, Qwen3 4B, Qwen3.5 752M, Qwen3.5 4.2B) they are about level with it (median gap within ±0.05).
- **Mistral is the exception to the matrix rule.** Its input embedding is a separate matrix, yet it behaves like the shared ones (median -0.13). So sharing the matrix is not the whole story; the training recipe (initialisation, whether embeddings are weight-decayed, learning rate) also matters, and it is not published.

## 4. The norm gap per language

![gap](figures/language_norm_gap.png)

**How to read it.**

- **Only the two models where the norm is a meter.**
- **The gap.** For each language, we take its own tokens with 20–200 occurrences per million tokens of that language, and compare their median norm with that of English tokens in the same frequency range.
- **The bars.** A bar to the left means the language's tokens were trained less than English tokens equally common in their own language. The black lines are 95% intervals.
- **Dark and light bars (Qwen2.5-7B only).** Dark bars are languages named on the model card; light bars are languages it does not name.

**What we see.**

- **Chinese is almost level with English in both models** (-0.02 and +0.04). Qwen is built around these two languages.
- **Qwen2.5-7B, languages named on the card:** gaps between -0.22 and -0.02.
- **Qwen2.5-7B, languages the card does not name:** -0.81 to -0.06. The largest gaps are all in this group: Amharic, Hebrew, Turkish, Polish, Persian.
- **Qwen3.5-9B narrows the gaps.** Its card claims 201 languages, and it is closer to English than Qwen2.5-7B in 15 of 21 languages. The biggest changes are Hebrew (-0.59 → -0.06), Turkish (-0.39 → -0.13), Polish (-0.39 → -0.15).
- **Converting gaps into amounts is only rough.** Within a language, the norm rises by about 0.08 (Qwen2.5-7B) or 0.08 (Qwen3.5-9B) per tenfold increase of frequency. A gap of −0.15 would therefore mean about 2 tenfold steps, i.e. tokens seen roughly 61 times less often than English tokens of the same within-language frequency. This conversion assumes the norm rises linearly with the logarithm of exposure, which fails near the untrained floor. For gaps beyond about −0.25 it gives absurd numbers, so read it only as an order of magnitude for the smaller gaps (top axis of the figure).

## 5. Where the norm does not count exposure

- **GPT-2** (card: English only). The few tokens of other languages it has are *larger* than English tokens of equal frequency (gaps +0.23–+0.37). Little-trained tokens keep larger norms here: the direction is reversed.
- **SmolLM3** (card: 6 main languages, plus Arabic, Chinese and Russian with fewer tokens). A meter should order these tiers, whatever its direction. The mean gap is +0.39 for its main languages, +0.28 for Arabic, Chinese and Russian, and +0.56 for the other languages. The other languages are furthest from English, but the main languages are further than Arabic, Chinese and Russian: the reverse of the card's order. So the norm does not track its documented language mix.
- **The smaller Qwen models** (shared matrix) show no consistent gap either. The same languages that are clearly separated in Qwen2.5-7B are close to English there.
- **A possible reason.** In a shared matrix, the output role keeps moving every row at every step, which can erase the record of how often the token was read.

## Caveats

- **No ground truth.** The language mixtures of the training data are not published. The model cards only say which languages are supported, so the comparison is qualitative.
- **OPUS-100 is not the training data.** Frequencies within a language are measured on OPUS-100 (mostly subtitles and web text, a few thousand sentences per language). They approximate, but are not, the frequencies in the training data.
- **The norm reflects more than exposure.** Tokens that appear in many different contexts tend to have smaller vectors, for example. The gap compares tokens of equal within-language frequency to reduce this, but cannot remove it.
- **Converting gaps into amounts of exposure** needs an assumption (a linear rise with log exposure) that is not checked here; treat it as an order of magnitude at best.

## Data and reproduction

- `language_exposure.csv`: for every model and language, the tokens per sentence relative to English, the rank correlation, the norm gap with its interval, and the number of tokens used.
- **To reproduce:** run `prenorm-embeddings`, then `prenorm-language-exposure`. The second step uses only tokenizers and about 12 MB of OPUS-100 text (Helsinki-NLP/opus-100, pinned revision), takes a few minutes, and runs no model.
