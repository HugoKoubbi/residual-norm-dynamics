# Which embedding vectors are small, and why?

**Follow-up:** do these norms reflect how much each language was trained? See [language_exposure.md](language_exposure.md).

[The embeddings page](README.md) showed that a few tokens have much smaller embedding norms than the others: a flat line at the bottom of the Qwen panels, and exactly zero vectors in Qwen2.5-7B, Qwen3.5-9B and Mistral. This page identifies those tokens for all 20 models.

**How.** Only the saved norms and each model's tokenizer are used; no model is run.

- **Categories.** Every token of the vocabulary is decoded and put in one category: special or reserved, raw byte, part of a multi-byte character, or the main writing system of its letters (Latin, CJK, Cyrillic, Thai, …), code-like, digits, punctuation, whitespace.
- **Reachability.** We also test whether the tokenizer can produce the token at all: we encode the token's own text and check that the same single token comes back. A token that fails is *unreachable*: it never appears in tokenized text, so during training the model never sees it, neither as input nor as the token to predict.

> ### Main findings
>
> 1. **Qwen2.5 and Qwen3: untrained tokens the tokenizer never produces, mostly Thai.**
>    - **They share one tokenizer,** with the same 1,906 unreachable tokens in all 7 sizes.
>    - **Their norm is the untrained level.** Their median norm equals the norm of the unused padding rows to three decimals (0.00–0.65 × the median depending on the model; exactly 0 in Qwen2.5-7B).
>    - **They dominate the smallest norms:** 48–99% of the 1% smallest.
>    - **83% of them are Thai words.** The pre-tokenizer cuts Thai words at their vowel and tone marks, so the merged tokens can never be produced.
>    - **Rare characters sit at the same level.** 78–1038 tokens that the tokenizer *can* produce have exactly the untrained norm too. 82–90% of them are single rare characters (rare Hangul syllables, CJK, Arabic presentation forms), apparently absent from the training data.
> 2. **Qwen3.5 (new tokenizer): rare tokens, not unreachable ones.** Its smallest norms are mostly Latin and Cyrillic word fragments. Only 7–12% of them fail the reachability test, and the tokens that fail it are trained (median norm 0.87–0.99 × the median). The near-zero tokens of Qwen3.5-9B are "glitch tokens": code identifiers (for example `␣ForCanBeConvertedToF`) and long Chinese boilerplate phrases from web pages.
> 3. **Mistral: zero vectors for tokens that are never used.** 922 tokens have a (nearly) zero vector: 769 reserved tokens (`[control_N]` and `<unk>`) and 140 byte-fallback tokens for bytes that never need a byte token. Plain ASCII characters all have their own tokens, and some bytes never occur in UTF-8 text.
> 4. **GPT-2 and SmolLM have no such tokens.** None of their tokens is unreachable and none is near zero. Their smallest norms are ordinary English pieces, and numbers in GPT-2.

## 1. Where the small norms are

![by id](figures/small_norms_by_token_id.png)

**How to read it.**

- **One dot per token.** The x-axis is its id in the tokenizer; the y-axis is the norm of its embedding divided by the model's median norm, so 1 is a typical token.
- **Grey dots** are ordinary tokens. The coloured dots are the special kinds of tokens named in the legend.
- **The dashed line** is the norm of the rows of the matrix beyond the tokenizer's vocabulary, which no text ever uses: what a row looks like when training never touches it through the input.

**What we see.**

- **Qwen2.5 and Qwen3.** The purple (unreachable) dots form a horizontal line exactly on the dashed padding level: they were trained exactly like rows no text uses.
  - **Where:** they cluster in id blocks from about 120k to 150k.
  - **Qwen2.5-7B:** its input and output embeddings are separate matrices, and the line sits at 0.
- **Qwen3.5-9B.** The unreachable tokens are spread among the others at normal norms. The few near-zero tokens are ordinary-looking grey dots: rare tokens rather than unreachable ones.
- **Mistral.** Two blocks of ids sit at zero: the reserved control tokens at the start of the vocabulary, then most of the byte tokens.
- **GPT-2** (for contrast): no coloured dots and no block of small norms.

## 2. What kind of tokens are the smallest?

![composition](figures/small_norms_composition.png)

**How to read it.**

- **One bar per model.** Left: the categories of the 1% of tokens with the smallest norms. Right: the same categories over the whole vocabulary.
- **Over-representation.** A colour much wider on the left than on the right means that kind of token is over-represented among the small norms.

**What we see.**

- **Qwen2.5 and Qwen3 are dominated by Thai.** Thai is 38–82% of their smallest norms, against 1.7% of their vocabulary. Korean, CJK and Arabic follow.
- **Frequent foreign words are small too.** In Qwen2.5-0.5B, 119 tokens are even below the untrained level. The very smallest are frequent function words of other languages: `␣و` (Arabic 'and'), `␣и` (Russian 'and'), `␣очень` (Russian 'very'), `␣và` (Vietnamese 'and'), `␣في` (Arabic 'in'). These words are not rare. In every Qwen model whose input and output share one matrix, they are among the smallest 7% of norms. In Qwen2.5-7B, whose input embedding is a separate matrix, the same words have larger norms than 66–99% of the tokens. Their small norm thus comes from the shared input/output matrix, not from rarity.
- **Qwen3.5 has a different mix.** Latin and Cyrillic fragments dominate; Cyrillic is 13–35% of its smallest norms against 7.5% of its vocabulary.
- **Mistral's smallest 1% are all special/reserved or byte tokens.**
- **GPT-2 and SmolLM's smallest tokens are mostly ordinary Latin pieces.** GPT-2 also has many numbers.

## 3. Are the unreachable tokens trained?

![unreachable](figures/small_norms_unreachable.png)

**How to read it.**

- **One panel per model** whose tokenizer has unreachable tokens.
- **Two histograms** of the norm divided by the median: reachable tokens (grey) and unreachable ones (purple).
- **The dashed line** is the padding-row norm.

**What we see.**

- **Qwen2.5 and Qwen3: a narrow spike at the padding level.** The purple histogram is a spike far below the grey one: the embedding of an unreachable token stays exactly where training leaves an unused row.
  - **Tied models.** The input embedding is also the output layer, so these rows still receive the small gradient that pushes every non-target logit down.
  - **Qwen2.5-7B (untied).** The input rows receive no gradient at all and end exactly at zero. Weight decay acting alone would produce this.
- **Qwen3.5: the two histograms largely overlap.** Its unreachable tokens have median norms of 0.87–0.99 × the median, far above the padding level: they are trained. In Qwen3.5-9B they are somewhat smaller than the others, with a tail toward zero. The standalone test therefore over-flags tokens for this tokenizer: they must be produced in context, or during training.

## Why the Thai tokens are unreachable in Qwen2.5 and Qwen3

- **An example.** The Thai word `มุม` (token 134062, norm 0.65 × the median in this model) is first cut by the pre-tokenizer into 2 pieces: `ม` + `ุม`. The cuts fall before `ุ`.
- **Why there.** The Thai vowel and tone signs in the word (Thai Character Sara U (Mn)) are Unicode *marks* (category M), not letters. The pre-tokenizer's regular expression groups letters (`\p{L}+`) and so cuts the word around them.
- **The merge itself exists.** Given the whole word at once, the BPE model does return the single token ([134062]). The token is in the vocabulary, but the pre-tokenizer never passes the whole word to BPE.

## Mistral's zero vectors

- **Reserved tokens.** 769 near-zero special tokens (ids 0, 3–770): the `[control_N]` tokens reserved in Mistral v0.3 for future use, plus `<unk>`. They never appear in text.
- **Byte tokens.** 140 of the 256 byte-fallback tokens are near zero. A byte token is only used to spell a character that has no token of its own:
  - **125 of the 128 ASCII bytes:** every ASCII character has its own token. The exceptions, with non-zero vectors, are NUL, tab, newline, which Mistral does spell with byte tokens.
  - **13 bytes that never occur in valid UTF-8** (0xC0, 0xC1, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD, 0xFE, 0xFF).
  - **2 lead bytes of accented Latin letters** (0xC2, 0xC3), all of which have their own tokens.
- **Other tokens.** 13 other tokens are near zero, 11 of them pieces of code ending with a Windows carriage return (\r), which the training text apparently did not contain: `*/\r`, `*/\r`, `());\r`, `';\r`, `/**\r`, `};\r`, `>?[<`, `//\r`, `});\r`, `};\r`, `});\r`, `]);\r`, `U+EFC0`.

## The smallest tokens, model by model

Text shown with spaces as ␣. 'reachable': encoding the token's text gives it back (— = not tested).

### Qwen2.5 494M

| id | text | category | ‖e‖ / median | reachable |
|---:|---|---|---:|---|
| 37524 | `␣و` | Arabic | 0.622 | yes |
| 7587 | `␣и` | Cyrillic | 0.634 | yes |
| 128632 | `␣очень` | Cyrillic | 0.638 | yes |
| 47742 | `␣và` | Latin | 0.638 | yes |
| 94482 | `␣เ` | Thai | 0.641 | yes |
| 150713 | `⚟` | punctuation/symbols | 0.641 | yes |
| 77273 | `␣في` | Arabic | 0.642 | yes |
| 147695 | `ꦕ` | other script | 0.642 | yes |
| 151290 | `𝄹` | punctuation/symbols | 0.644 | yes |
| 134221 | `התחיל` | Hebrew | 0.644 | yes |
| 149697 | `ⵀ` | other script | 0.645 | yes |
| 147675 | `ࡒ` | other script | 0.645 | yes |

### Qwen2.5 7.6B

| id | text | category | ‖e‖ / median | reachable |
|---:|---|---|---:|---|
| 151664 | `<\|file_sep\|>` | special/reserved | 0.000 | — |
| 135441 | `บันทึก` | Thai | 0.000 | no |
| 135440 | `บันท` | Thai | 0.000 | no |
| 135438 | `ไปยัง` | Thai | 0.000 | no |
| 135400 | `ช่วยเหลือ` | Thai | 0.000 | no |
| 135395 | `สู้` | Thai | 0.000 | no |
| 135383 | `ดีกว่า` | Thai | 0.000 | no |
| 135367 | `เสร็จ` | Thai | 0.000 | no |
| 135366 | `เสร็` | Thai | 0.000 | no |
| 135355 | `สิทธิ์` | Thai | 0.000 | no |
| 148885 | `良` | CJK | 0.000 | no |
| 135319 | `ได้ว่า` | Thai | 0.000 | no |

### Qwen3 4B

| id | text | category | ‖e‖ / median | reachable |
|---:|---|---|---:|---|
| 149098 | `쏸` | Korean | 0.301 | yes |
| 150538 | `ᕛ` | other script | 0.301 | yes |
| 151547 | `솊` | Korean | 0.301 | yes |
| 151030 | `짥` | Korean | 0.301 | yes |
| 151231 | `ﴰ` | Arabic | 0.301 | yes |
| 150306 | `숕` | Korean | 0.302 | yes |
| 149856 | `ﱅ` | Arabic | 0.302 | yes |
| 151083 | `퍿` | Korean | 0.302 | yes |
| 151209 | `ﰿ` | Arabic | 0.302 | yes |
| 150895 | `뎟` | Korean | 0.302 | yes |
| 150994 | `쒯` | Korean | 0.302 | yes |
| 150858 | `굛` | Korean | 0.302 | yes |

### Qwen3.5 9B

| id | text | category | ‖e‖ / median | reachable |
|---:|---|---|---:|---|
| 178519 | `ссуа` | Cyrillic | 0.000 | no |
| 107517 | `承担一切因您的行为而` | CJK | 0.001 | no |
| 233708 | `tedothi` | Latin | 0.004 | yes |
| 76550 | `␣ForCanBeConvertedToF` | Latin code-like | 0.009 | yes |
| 107656 | `后至多加` | CJK | 0.014 | yes |
| 76549 | `␣ForCanBeConverted` | Latin code-like | 0.015 | yes |
| 214963 | `␣szexf` | Latin | 0.016 | no |
| 138563 | `承担一切因您的行为而直接或间接` | CJK | 0.017 | no |
| 107618 | `受苹果公司新规定` | CJK | 0.019 | yes |
| 157743 | `립어드바이저` | Korean | 0.019 | yes |
| 242037 | `␣ตามระดับโรงแรม` | Thai | 0.020 | no |
| 144666 | `葉影幽` | CJK | 0.025 | yes |

### Mistral 7.2B

| id | text | category | ‖e‖ / median | reachable |
|---:|---|---|---:|---|
| 0 | `<unk>` | special/reserved | 0.000 | — |
| 602 | `[control_600]` | special/reserved | 0.000 | — |
| 603 | `[control_601]` | special/reserved | 0.000 | — |
| 604 | `[control_602]` | special/reserved | 0.000 | — |
| 605 | `[control_603]` | special/reserved | 0.000 | — |
| 606 | `[control_604]` | special/reserved | 0.000 | — |
| 607 | `[control_605]` | special/reserved | 0.000 | — |
| 608 | `[control_606]` | special/reserved | 0.000 | — |
| 609 | `[control_607]` | special/reserved | 0.000 | — |
| 610 | `[control_608]` | special/reserved | 0.000 | — |
| 611 | `[control_609]` | special/reserved | 0.000 | — |
| 612 | `[control_610]` | special/reserved | 0.000 | — |

## Caveats

- **The reachability test is a standalone test.** It tokenizes each token's text alone. A token can be produced inside longer text even if its text alone tokenizes differently (BPE merges depend on the neighbours), so 'unreachable' is an upper bound. The Qwen3.5 histograms show the test over-flags there.
- **Untrained is inferred, not observed.** It is inferred from the norms (equal to rows no text uses) and from reachability; the training data are not available.
- **Scripts are a coarse category.** A token is classified by the main Unicode script of its letters.

## Data and reproduction

- `small_norms_by_category.csv`: for every model and category, the number of tokens, their share among the 1% smallest, the over-representation factor, their median norm, and how many are near zero or unreachable.
- **To reproduce:** run `prenorm-embeddings`, then `prenorm-embedding-tokens`. This uses tokenizers only, takes about a minute, and runs no model.
