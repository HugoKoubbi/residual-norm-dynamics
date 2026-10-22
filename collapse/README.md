# Collapse: how the tokens of a text are arranged, layer after layer

The [depth statistics](../stat/README.md) followed the **length** of each token's vector through 20 language models, summarised by medians over tokens. This page looks at the **cloud of token vectors as a whole**:

- where the vectors point relative to each other;
- how many directions they use;
- how they group across the corpus;
- which part of each block (attention or MLP) is responsible.

Every statistic uses *directions only* (x/‖x‖), so it does not depend on the norm growth studied before. Each is shown text by text, token by token or model by model, rather than as a single median.

> ### Main findings
>
> 1. **Tokens become more alike with depth, but never collapse to one direction.** The mean cosine between the tokens of a text grows from the input to the last block in 20 of 20 models, from 0.05–0.47 to 0.31–0.85. A full collapse would be 1.
> 2. **Two behaviours at the end of the network.** 14 models re-align their tokens strongly in the last layers, reaching 0.51–0.85 before the last block. 6 models (SmolLM3 3.1B, Qwen3.5 752M, Qwen3.5 1.9B, Qwen3.5 4.2B, Qwen3.5 9B and Mistral 7.2B) keep them distinct, at 0.31–0.40.
> 3. **Attention brings tokens together; the MLP pushes them apart.** Over the whole network, attention raises the similarity in 20 of 20 models and the MLPs lower it in 19 of 20. Every curve on this page is the balance of these two forces.
> 4. **The last phase of fast norm growth is where tokens re-align,** in 14 of the 14 re-aligning models. In the other 6, that phase brings little or no re-alignment, although in 5 of them the norm still grows faster there than in the middle of the network.
> 5. **Neural collapse is only partial.** Deeper layers group tokens more and more by the word they will predict (19 of 20 models). But in 20 of 20 models the grouping by the token itself stays tighter at every depth, and both stay far from the collapsed limit.

## Contents

1. [What collapse looks like: one text](#1-what-collapse-looks-like-one-text)
2. [How similar are the tokens of a text?](#2-how-similar-are-the-tokens-of-a-text)
3. [Beyond the average: individual tokens](#3-beyond-the-average-individual-tokens)
4. [How many directions do the tokens use?](#4-how-many-directions-do-the-tokens-use)
5. [One text seen from above](#5-one-text-seen-from-above)
6. [Who makes tokens alike: attention or MLP?](#6-who-makes-tokens-alike-attention-or-mlp)
7. [The same, model by model](#7-the-same-model-by-model)
8. [Neural collapse: grouped by word, or by what comes next?](#8-neural-collapse-grouped-by-word-or-by-what-comes-next)
9. [The norm phases seen through the geometry](#9-the-norm-phases-seen-through-the-geometry)
10. [What this says about architecture](#10-what-this-says-about-architecture)

## The quantities, in plain words

Every quantity uses the **direction** of each token vector, x̂ = x/‖x‖. It is measured at the input of each normalisation layer, as in the rest of the project. The **first token of every text is left out**: it is an 'attention sink' with a huge norm and a direction of its own. Including it would change the mean cosine by at most 0.020.

| Name | Definition | What it measures | Range |
| --- | --- | --- | --- |
| **mean cosine** | average of x̂ᵢ·x̂ⱼ over all pairs of tokens i ≠ j of one text | how alike the tokens of a text are | 0: unrelated directions · 1: all identical (full collapse) |
| **effective number of directions** | participation ratio (Σλ)²/Σλ² of the token cloud of one text, after removing its mean direction (λ: variances along the principal axes) | over how many independent directions the *differences* between tokens are spread | 1: a single line · n−1 for n tokens spread evenly |
| **cosine with the text's mean direction** | x̂ᵢ · (mean of the x̂ / its length), per token | how much each token follows the common direction of its text | −1 to 1 |
| **attention / MLP contribution** | change of the mean cosine across one attention (or DeltaNet) sublayer, or across one MLP sublayer | which part of the block makes tokens alike | > 0: brings tokens together |
| **NC1 ratio** | tr Σ_W / tr Σ_B over the corpus, for groups of tokens: spread of the tokens around their group mean divided by the spread of the group means | how well the groups are separated | 0: each group collapsed to a point · large: groups mixed |

**Groups for NC1.** They are either the **token itself** (all occurrences of 'the', of ',', ...) or the **next token** (all tokens followed by 'the', ...). We use the 40 most frequent ones in the 64 texts.

**Neural collapse.** This is what happens at the end of training in image classifiers. The last-layer features of each class shrink to their class mean (NC1 → 0), and the class means spread out as a regular simplex (NC2). For a language model, the natural 'class' of a position is the next token, which is what panel B of section 8 tests.

## 1. What collapse looks like: one text

![example](figures/example_similarity.png)

**How to read it.**

- **Rows** are three models with different designs: GPT-2 (LayerNorm, learned positions), Qwen3 (RMSNorm, rotary positions) and Qwen3.5 (hybrid with Gated DeltaNet).
- **Columns** are five depths.
- **Each square** compares the first 96 tokens of the same text with each other. Pixel (i, j) is the cosine between tokens i and j: red means same direction, white orthogonal, blue opposite.
- **The diagonal** is always dark red (each token with itself).

**What we see.**

- **Input (0%): white, with isolated red dots.** At the input, tokens point in unrelated directions. The red dots are *repeated words*. In Qwen3 and Qwen3.5, two occurrences of the same word are exactly the same vector, because position only enters inside attention. GPT-2 adds a position vector, so its repeats differ.
- **Deeper: red almost everywhere.** All tokens now share a common direction. This is the well-known *anisotropy* of language-model representations, and it is what the mean cosine of section 2 measures.
- **White stripes: tokens that keep their own direction.** Deep in the network they are mostly pieces of rare names cut into sub-words ('Wh|ish|aw', 'Raven|hill', 'Boul|ter' in this text).
- **Row 0 is the first token.** It points in its own direction; in GPT-2 it is even blue (opposite).

## 2. How similar are the tokens of a text?

![pairwise](figures/pairwise_cosine.png)

**How to read it.**

- **Panels and colours.** One panel per family, one colour per model.
- **Thin and thick lines.** Each **thin line is one text** (64 per model); the thick line is their average.
- **The x-axis** is the position in the network as a fraction of the layers. Both points of each block are shown (before attention and before the MLP), which explains the small zigzags.
- **The y-axis** is the mean cosine between the tokens of a text.

**What we see.** The shape depends strongly on the family.

- **GPT-2: up, down, up.** Similarity rises over the first blocks (to 0.56–0.82), then dips through the middle (4 of 4 models; lowest at 58–81% of the depth), and rises sharply in the last fifth.
- **SmolLM2: a plateau, then a rise.** It stays near 0.5 up to the middle, then rises to 0.68–0.75 before the last block.
- **Qwen2.5 and Qwen3: low, then a steady rise.** Similarity stays low after the first blocks (lowest 0.23–0.36), then rises steadily through the second half, to 0.51–0.73.
- **Qwen3.5: a large first-block jump, then a fall.** In the two larger models the first block makes the tokens almost identical (up to 0.95 in the 9B). The following layers then spread them apart again, down to 0.34–0.40.
- **SmolLM3 and Mistral: low throughout.** They stay low everywhere (0.31–0.33 before the last block).
- **The first block often jumps.** It raises the mean cosine by more than 0.1 in 18 of 20 models: right after the embedding, a large component shared by every token is added.
- **The last block moves it again.** It changes the mean cosine by -0.15 to 0.17, downwards in 13 of 20 models.
- **Texts agree.** The thin lines stay close to their mean (standard deviation over texts 0.018–0.049 before the last block). This is a property of the model, not of a particular text.

## 3. Beyond the average: individual tokens

![distribution](figures/token_distribution.png)

**How to read it.**

- **Panels.** One panel per family, showing its largest model.
- **The quantity.** For every token, the cosine between its vector and the common (mean) direction of its text.
- **The curves.** Each curve is the histogram of that cosine over all ~11,000 tokens of the 64 texts, at one depth. Colours go from light (input) to dark (output).
- **Shape.** A tall narrow peak means nearly all tokens follow the shared direction to the same degree; a broad curve means tokens differ.

**What we see.**

- **The input is broad and low.** The distribution lies mostly below 0.5: there is no shared direction yet. SmolLM3 even spreads from −0.4 to 0.9.
- **Deeper, there is a single peak.** The shared direction is followed by almost every token, not by a subset; no second group of tokens appears.
- **Where the peak sits repeats section 2.** On average, the cosine with the mean direction is the square root of the mean cosine (exactly, for long texts). So the peak moves as in section 2: for example, Qwen3.5 9B jumps to 0.85 at 25% of the depth and comes back to about 0.7.
- **The width is the new information.** A narrow peak (Qwen3 4B at the output, Qwen3.5 9B at 25%) means all tokens share the direction to the same degree. SmolLM3 and Mistral keep broad peaks: their tokens follow the common direction unevenly.
- **The left tail is a minority.** It is the few tokens that keep their own direction, the white stripes of section 1 (visible in GPT-2).

## 4. How many directions do the tokens use?

![dimension](figures/effective_dimension.png)

**How to read it.**

- **The common direction of the text is removed first;** it would otherwise dominate everything.
- **The y-axis** counts over how many independent directions the remaining differences between tokens are spread. For example, 40 means about forty directions carry most of the variation.
- **Line and band.** The line is the median over the 64 texts; the band covers the middle half of the texts. Log scale.
- **For scale:** a text has about 200 tokens here, and the vectors have d = 576 to 5120 coordinates.

**What we see.**

- **The cloud is low-dimensional at every depth.** The tokens of a text use about 29 directions at the input (median over models). This rises to 50 at the widest point, falls to 33 before the last block and to 21 at the output. That is far fewer than the number of tokens or coordinates.
- **Widen early, then narrow.** The widest point comes in the first quarter of the network for 15 of 20 models; it comes later for GPT-2 124M, GPT-2 355M, GPT-2 774M, SmolLM2 135M and SmolLM2 1.7B. The output is narrower than the widest point in 20 of 20 models.
- **The narrowing is strongest in two GPT-2 models.** GPT-2 355M and 1.6B end with only 5–6 directions.
- **Similar and flat are different things.** Section 2 says whether tokens point the same way. This section says whether their differences are confined to a few directions. In the late layers both happen.

## 5. One text seen from above

![pca](figures/pca_example.png)

**How to read it.**

- **Each dot** is a token of the example text, coloured by its position (light: start, dark: end).
- **Its coordinates** are its projection on the two directions along which the tokens of this text differ most. This is the best possible flat picture of the cloud.
- **The panel title** says how much of the total variation these two directions capture. A high value means the picture is faithful; a low value means most of the structure lies in other directions.

**What we see.**

- **The middle layers are the least flat.** Two directions capture only about 10% of the variation there, as section 4 predicts: the cloud is spread out.
- **The output is flatter.** The share rises at the output (to 39% in GPT-2), and the cloud stretches along a curve.
- **Position.** At the input of GPT-2 the colours separate (light at the top, dark at the bottom): the learned position vectors are one of the main axes. In the last layer of Qwen3 the colours line up again along the main axis.

## 6. Who makes tokens alike: attention or MLP?

![attn_mlp](figures/attention_vs_mlp.png)

**How to read it.**

- **Each block has two sublayers.** **Attention** (or **Gated DeltaNet** in Qwen3.5) mixes information *between* tokens. The **MLP** transforms each token *on its own*.
- **What is plotted.** For every sublayer, we measure how much the mean cosine of section 2 changes across it, and add these changes up from the input.
- **Lines.** Solid lines are attention, dashed lines MLP, and the same colour is the same model. Both start at 0.
- **Reading direction.** A rising curve means that kind of sublayer makes tokens more alike. At the right end, solid + dashed is the total change of section 2.

**What we see.**

- **Solid lines go up, dashed lines go down.** Over the whole network, attention adds 0.12–1.89 to the mean cosine, while the MLPs remove up to 1.37.
- **Section 2 is often the small difference between two large opposite effects.** For example, in SmolLM2 1.7B attention adds +1.89 and the MLPs -1.37, for a net change of +0.52.
- **This matches theory.** Attention takes weighted averages of the tokens, and repeated averaging drives all tokens towards the same vector. Pure self-attention is known to lose rank this way (Dong, Cordonnier & Loukas, 2021, *Attention is not all you need: pure attention loses rank doubly exponentially with depth*), with MLPs and skip connections slowing the loss. Here the two forces act with opposite signs in trained models.
- **Exceptions are local.** One example: the first MLP of GPT-2 355M alone adds about 0.45 to the mean cosine (the jump at the left of its dashed curve).
- **Qwen3.5 9B.** The jump of section 2 comes from the first mixer, and the MLPs then pull the tokens apart block after block.

## 7. The same, model by model

![sublayers](figures/sublayer_summary.png)

**How to read it.**

- **One row per model.**
- **Each marker** is the change caused by a *typical* sublayer of that kind: the median over the blocks of the model. The bar shows the middle half of the blocks.
- **The vertical line at 0** separates 'brings tokens together / adds directions' (right) from 'pushes apart / removes directions' (left).
- **Qwen3.5.** For the hybrids, the DeltaNet sublayers (3 out of every 4 blocks) and the full-attention sublayers are shown separately.

**What we see.**

- **A. Similarity.** A typical attention sublayer brings tokens together in 20 of 20 models; a typical MLP pushes them apart in 18 of 20.
- **Qwen3.5.** Both kinds of mixer bring tokens together (median per sublayer: DeltaNet 0.008–0.046, full attention 0.017–0.026). Its MLPs push apart harder than in any other family except SmolLM2 1.7B (-0.039 to -0.025).
- **B. Number of directions.** Attention also *reduces* the number of directions in 19 of 20 models, while the MLP increases it in 14 of 20. The pattern is the same as for similarity, but weaker and less consistent.

## 8. Neural collapse: grouped by word, or by what comes next?

![nc](figures/neural_collapse.png)

**How to read it.**

- **Grouping.** Tokens of all 64 texts are put into groups in two ways: **A**, by the token itself, and **B**, by the next token (the one the model must predict).
- **The y-axis** is the NC1 ratio: spread *inside* the groups divided by spread *between* the groups. **Lower means tighter, better separated groups;** 0 would be perfect collapse.
- **Grey band:** the same ratio when tokens are put into groups at random (same group sizes). It is what 'no grouping at all' looks like.
- **C** divides B by A: above 1, tokens are still grouped more by what they *are* than by what *follows*.
- **One line per model,** coloured by family. Log scales.

**What we see.**

- **Both groupings are far from random at every depth.** After the input, both ratios stay below 16, against about 117 for random groups.
- **A: context pulls the occurrences of a word apart.** At the input every occurrence of a word is (nearly) the same vector, so the ratio is about 0. It then grows with depth in 20 of 20 models, from 0.43 after the first block to 3.1 at the output (medians). This is *contextualisation*: the same word gets different vectors in different sentences.
- **B: tokens gather by what they will predict.** After the first block the ratio falls in 19 of 20 models, from 6.4 to 4.1 (medians). Most of the decrease happens in the second half of the network (18 of 19 models).
- **C: the gap closes but never reverses.** The ratio B/A falls from 9 or more after the first block to 1.01–2.08 at the output. It never goes below 1 (in 20 of 20 models), so even at the output a token's vector says a little more about the token itself than about the next one. The five models closest to 1 are Qwen2.5 3.1B, Qwen3 4B, Qwen3 1.7B, Qwen2.5 1.5B and Qwen2.5 7.6B (1.01–1.16).
- **NC2: the group means are not a regular simplex.** The mean cosine between the next-token group means at the output is -0.018 to 0.009, close to the value of a regular simplex (−1/39 = -0.026). But the pairwise cosines vary a lot (standard deviation 0.23–0.57; 0 for a simplex), and the group means have unequal lengths (coefficient of variation 0.30–0.55; 0 for a simplex).
- **Conclusion.** Pre-trained language models show the *direction* of neural collapse (tokens organised by their prediction near the output) but not its *limit*. This is expected: the next word is uncertain, and the same context must support many possible continuations.

## 9. The norm phases seen through the geometry

![phases](figures/norm_phases.png)

**How to read it.**

- **The phases.** The [depth statistics](../stat/README.md) split every model into three phases of norm growth: early (fast), middle (slow) and late (fast), with breakpoints τ1 and τ2 found for each model.
- **What is plotted.** For every model and phase, we fit a straight line to the mean cosine (A) and to log(effective number of directions) (B), and plot its slope per 10% of the depth.
- **Lines.** Each thin line is one model; the black line is the median over models. Above 0, the quantity grows in that phase.

**What we see.**

- **A: the late phase is where tokens re-align.** The median slope goes from +0.011 in the middle phase to +0.053 in the late phase. It is larger in the late phase for 17 of 20 models. In the re-aligning models, fast norm growth at the end comes with tokens turning towards a common direction.
- **The two end behaviours separate here.** The 6 models that keep tokens distinct have late slopes of -0.033 to 0.026, against 0.034–0.207 for the others, with no overlap. Yet in 5 of them the norm grows faster in the late phase than in the middle one (all except Mistral 7.2B): fast norm growth does not *require* tokens to align.
- **B: the cloud flattens in the late phase.** The number of directions shrinks faster there in 16 of 20 models (median slope -0.025 → -0.056).
- **Caution.** The early phase often has few layers, so its slopes are noisy. They are missing for models whose first phase has fewer than three layers.

## 10. What this says about architecture

Ranges over the models of each family. *Input* is the embedding; *output* is the input of the final normalisation.

| Family | Models | Normalisation | Mean cosine: input → after block 1 → lowest (at depth) → before the last block → output | Effective directions: input → highest → output | NC1 next / current word at the output |
| --- | --- | --- | --- | --- | --- |
| GPT-2 | 124M, 355M, 774M, 1.6B | LayerNorm | 0.10–0.47 → 0.34–0.82 → 0.41–0.66 (58–81%) → 0.60–0.85 → 0.60–0.86 | 12–37 → 43–52 → 5–35 | 1.3–2.1 |
| SmolLM2 | 135M, 362M, 1.7B | RMSNorm | 0.05–0.09 → 0.24–0.50 → 0.46–0.52 (12–25%) → 0.68–0.75 → 0.56–0.60 | 12–35 → 33–49 → 12–15 | 1.4–1.8 |
| SmolLM3 | 3.1B | RMSNorm | 0.11 → 0.26 → 0.16 (8%) → 0.33 → 0.37 | 7 → 56 → 14 | 1.5 |
| Qwen2.5 | 494M, 1.5B, 3.1B, 7.6B | RMSNorm | 0.06–0.07 → 0.10–0.36 → 0.23–0.25 (11–29%) → 0.51–0.69 → 0.46–0.65 | 26–40 → 47–55 → 20–23 | 1.0–1.4 |
| Qwen3 | 596M, 1.7B, 4B | RMSNorm | 0.05–0.08 → 0.25–0.40 → 0.32–0.36 (7–25%) → 0.65–0.73 → 0.60–0.69 | 32–34 → 46–55 → 18–26 | 1.1–1.4 |
| Qwen3.5 | 752M, 1.9B, 4.2B, 9B | RMSNorm (1 + weight) | 0.07–0.09 → 0.21–0.95 → 0.24–0.35 (8–75%) → 0.34–0.40 → 0.40–0.49 | 23–44 → 46–60 → 22–24 | 1.3–1.6 |
| Mistral | 7.2B | RMSNorm | 0.06 → 0.27 → 0.18 (12%) → 0.31 → 0.29 | 49 → 65 → 36 | 1.4 |

**Common to every model.**

- **Opposite sublayers.** Attention-type sublayers (including Gated DeltaNet) make tokens alike; MLPs make them different.
- **Low dimension.** The token cloud of a text uses only a few dozen directions.
- **First block.** It often adds a large component shared by all tokens.
- **Partial collapse.** Near the output, tokens are organised more and more by the word to predict, without reaching neural collapse.

**What differs: re-aligning at the end or not.**

- **Re-align strongly** (14 models: every GPT-2, SmolLM2, Qwen2.5, Qwen3 model): 0.51–0.85 before the last block.
- **Stay distinct** (SmolLM3 3.1B, Qwen3.5 752M, Qwen3.5 1.9B, Qwen3.5 4.2B, Qwen3.5 9B and Mistral 7.2B): 0.31–0.40.
- **The cause is not clear.** The normalisation type does not decide it: both groups use RMSNorm. Neither does the hybrid mixer: SmolLM3 and Mistral use standard attention. Size does not either: the second group spans 0.75B to 9B. With 20 public checkpoints, which also differ in data and training, we cannot tell which design or training choice causes it.
- **Two different routes to the same end level.** In Qwen3.5 the MLPs push tokens apart harder than almost anywhere else (section 7). In SmolLM3 3.1B and Mistral 7.2B, attention brings tokens together less than in most models (total 0.47–0.62, against a median of 0.82 for the re-aligning models).
- **Grouping by the next word.** The models that come closest to it are all Qwen2.5 or Qwen3 (1.01–1.16 at the output, section 8).

**Specific to GPT-2 (LayerNorm, learned positions).**

- **Shape.** Similarity dips through the middle and climbs sharply in the last fifth.
- **Positions are visible at the input.** The learned position vectors make even repeated words differ.

**Specific to the rotary-position models (all the others).**

- **Repeated words start identical,** because the embedding carries no position.

## Caveats

- **A shared direction is not collapse.** A common direction (anisotropy) raises the mean cosine even when tokens carry different information. Sections 4, 5 and 8 remove it or look at what differs between tokens.
- **The groups are only the most frequent words.** NC statistics use the 40 most frequent words or next words (mostly function words and punctuation) on 64 texts of about 200 tokens. Rarer words could behave differently.
- **These are measurements, not interventions.** The sublayer contributions are measured differences between sites, not the effect of removing a sublayer. The links with the norm phases are correlations across 20 checkpoints that also differ in data, width and training. The threshold separating the two end behaviours (0.45 before the last block) was chosen after looking at the data, in the gap between 0.40 and 0.51.
- **bfloat16 for the largest models.** The 7–9B models run in bfloat16, validated against float32 on smaller models of the same families (see the main README).

## Data and reproduction

- `summary.csv` has one row per model with every number quoted above.
- **Raw arrays (local, not versioned).** They are in `runs/*_collapse_*/models/*/collapse.npz`: per-text statistics at every site, per-token cosines with the text direction, the corpus statistics for each group, and the example matrices and projections.
- **To reproduce:** run `prenorm-collapse --config configs/<config>.yaml` (MPS, one fresh process per model), then `prenorm-collapse-report`.
