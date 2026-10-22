# Backward pass: how the error signal travels through depth

The previous pages followed the **forward** pass:

- the token vectors x and their norm ([stat/](../stat/README.md));
- their geometry ([collapse/](../collapse/README.md)).

This page measures the **backward** pass of 16 of the same models on the same 64 WikiText texts. It looks at the gradient of the next-token loss with respect to each token vector, g = ∂loss/∂x, at exactly the same points. This is the signal that training uses to change the network. Its size at a given depth says how strongly the loss reacts to a change of the token vectors there.

**Not measured: Qwen3.5-4B-Base, Qwen2.5-7B, Qwen3.5-9B-Base, Mistral-7B-v0.3.** Their backward pass needs about 20–24 GB of memory. On the 32 GB Mac it could not run next to another program that was using 17 GB, so it was left out. Their forward results are on the other pages.

> ### Main findings
>
> 1. **The error signal grows going backward.** From the last block to the first, the gradient becomes larger in 16 of 16 models, by a factor of 1.5–54.5.
> 2. **It follows the norm, but only partly.** Across the middle blocks, ‖g‖ ∝ ‖x‖^β with β = -0.89 to -0.56 (median -0.71). For example, where the norm grows ×20, the gradient shrinks by about ×8, not ×20. Going toward the output, the gradient decreases less than the norm increases in 16 of 16 models.
> 3. **The loss ignores the length of the vectors.** The gradient is orthogonal to the token's own vector: its median cosine with x is at most 0.012 in absolute value, below the cosine of two random directions in 16 of 16 models. It is exactly 0 at the final normalisation.
> 4. **Attention and MLP play different roles going backward.** Attention amplifies the error signal (16 of 16 models) while keeping its direction. The MLP turns it more (16 of 16 models) and usually amplifies it less (12 of 16).
> 5. **Early tokens get larger gradients deeper in the backward pass.** At the input, tokens at the start of a text receive 5–13× the gradient of tokens at the end; at the output only 1.1–1.6×.

## Why should the gradient follow the norm?

**Each block adds an update computed from the normalised vector x/‖x‖.**

- **Forward,** the norm grows by roughly the size of the update relative to the vector, ‖Δx‖/‖x‖, weighted by how aligned the update is with x.
- **Backward,** the gradient picks up the derivative of the update. Because the update reads x through a normalisation, that derivative carries a factor 1/‖x‖, so it is also of the order of ‖Δx‖/‖x‖.
- **The same relative steps drive both,** which is why log‖g‖ and log‖x‖ move together.

**But nothing forces the exponent to be −1.** The two directions weigh the steps differently: alignment of the update with x forward, alignment of its derivative with the gradient backward. The value β = −1, ‖g‖ ∝ 1/‖x‖, would describe a network that is exactly insensitive to rescaling its residual stream, which a pre-norm network is not, because rescaling x changes the balance between the old content of the stream and what later blocks add. β is therefore a measured property of each trained network.

## 1. The size of the error signal

![gradient](figures/gradient_norm.png)

**How to read it.**

- **The y-axis** is the norm of the gradient for each token, ‖g‖, on a log scale. The line is the median over the ~11,000 tokens; the band covers the middle half of the tokens.
- **The x-axis** is the depth, as on all the other pages. The backward pass reads it from **right to left**: it starts at the output (1.0), where the loss is computed, and travels back to the embedding (0.0).
- **The loss** is the *sum* of the per-token losses of a text. A token's own error therefore enters with weight 1, whatever the length of the text.

**What we see.**

- **The gradient grows toward the input in 16 of 16 models.** The median ‖g‖ is 0.02–3.10 before the last block and 0.14–13.08 after the first block.
- **The shape mirrors the norm curves of stat/ upside down.** After the first block the curves decline slowly, then faster in the second half of the network, where the norm grows fastest (the last norm phase). The last block often raises the gradient slightly again.
- **The first block multiplies the gradient going back to the embedding.** The factor is 1.2–18.9 (median 8.3): at least ×5 in 12 of 16 models, smaller in SmolLM3 3.1B, Qwen3 4B, Qwen3.5 752M, Qwen3.5 1.9B. Forward, the first block also changes the stream the most (see [collapse/](../collapse/README.md), section 2).
- **Levels follow the norms.** The levels differ by a factor of up to 173 between models, and they follow the norms: models whose residual stream is short have large gradients, and models with long vectors have small ones (section 2 shows that the product of the two is similar across models).

## 2. Taking the norm out: ‖g‖·‖x‖

![gx](figures/gradient_times_norm.png)

**How to read it.**

- **The quantity.** For each token we multiply the gradient by the norm of the vector at the same place.
- **What it means.** ‖g‖·‖x‖ is how much the loss changes when the vector is pushed by, say, 1% of its own length: a sensitivity that does not depend on the scale of the vectors.
- **What a flat curve means.** It would mean the gradient shrinks exactly as the vector grows (β = −1).

**What we see.**

- **The output is similar in every model.** At the output, the value is 53–119 in every model, although the raw gradient there differs by a factor 173 between models. Measured relative to the length of the vectors, all models are about equally sensitive to their last representation.
- **The middle is flatter than ‖g‖ alone in 12 of 16 models.** Across blocks 2 to L−1, ‖g‖·‖x‖ changes by a factor 1.2–5.3, while ‖g‖ alone changes by 1.5–54.5.
- **Exceptions.** GPT-2 355M, GPT-2 774M, GPT-2 1.6B, SmolLM3 3.1B: there the norm grows much more than the gradient, so the product rises toward the output.
- **It rises toward the output in general.** With β ≈ -0.7, ‖g‖·‖x‖ ∝ ‖x‖^(1+β) ≈ ‖x‖^0.3: it increases slowly with the norm.

## 3. The law, measured

![law](figures/gradient_norm_law.png)

**How to read it.**

- **A** puts, for every block, the log of the norm growth on the x-axis and the log of the gradient change on the y-axis, both measured from block 1. A line of slope −1 (dotted) would be ‖g‖ ∝ 1/‖x‖.
- **B** gives the fitted slope β for each model.
- **C** compares the two total amplifications: how much the norm grows from block 1 to block L−1 (x), and how much the gradient grows over the same blocks in the backward direction (y). The dotted diagonal means equal.

**What we see.**

- **Straight lines.** The lines of A are nearly straight (R² 0.85–1.00): over the middle blocks, the gradient is well described by a power of the norm.
- **Flatter than −1.** The slopes are -0.89 to -0.56, flatter than −1 in 16 of 16 models. They are within 0.25 of −1 in 6 (GPT-2 124M, SmolLM2 1.7B, Qwen3 596M, Qwen3 1.7B, Qwen3 4B, Qwen3.5 1.9B); the flattest are GPT-2 774M, SmolLM3 3.1B.
- **The backward pass amplifies less than the forward pass.** C lies below the diagonal for 16 of 16 models: the norm grows ×4–195 between block 1 and block L−1, the gradient only ×1.5–54.5.

## 4. Does the loss care about the length of the vectors?

![radial](figures/radial_component.png)

**How to read it.**

- **The quantity.** For each token, the cosine between the descent direction −g and the vector x.
- **Positive** means the loss would decrease if the vector were made a little longer; **negative**, shorter; **0**, the length does not matter.
- **The dotted lines** show 1/√d, the typical cosine between two unrelated directions in dimension d.

**What we see.**

- **The median cosine is essentially 0 at every depth:** at most 0.012 in absolute value in the middle blocks, against 1/√d = 0.020–0.042.
- **The gradient lies in the directions orthogonal to x.** At the final normalisation it is exactly orthogonal, because nothing but the norm reads that vector.
- **The loss does not push on the norm.** To first order, the norm of a token vector is not something the loss pushes on. Its growth comes from the blocks adding their updates, not from the gradient asking for it at that point.

## 5. Sublayer by sublayer

![sublayers](figures/sublayer_gradient.png)

**How to read it.**

- **One row per model.**
- **A: amplification.** For every attention (or DeltaNet) and MLP sublayer, the log ratio of the gradient before the sublayer to the gradient after it. Positive means the error signal grows as it passes back through. 0.03 is about +3%.
- **B: rotation.** The cosine between the two gradients. 1 means the sublayer passes the error signal back with an unchanged direction, i.e. the skip connection dominates.
- **Markers and bars.** Each marker is the median over the blocks of the model; the bar shows the middle half of the blocks.

**What we see.**

- **Attention amplifies.** A typical attention sublayer amplifies the gradient going backward in 16 of 16 models, by 1–10% (median over blocks).
- **The MLP usually amplifies less.** Less than attention in 12 of 16 models. A typical MLP amplifies the gradient by more than 0.5% in 8 of 16 models. It leaves the size unchanged (within ±0.5%) in 5 (GPT-2 124M, GPT-2 1.6B, SmolLM2 135M, Qwen2.5 3.1B, Qwen3.5 752M), and shrinks it in 3 (GPT-2 355M, GPT-2 774M, SmolLM3 3.1B).
- **The MLP turns the signal more.** Its median cosine is 0.73–0.95, against 0.92–0.98 for attention; attention keeps the direction better in 16 of 16 models.
- **This mirrors the forward roles of [collapse/](../collapse/README.md).** Attention mixes tokens and makes them alike; backward, it gathers the errors of many tokens into each one, so the signal grows but keeps its overall direction. The MLP acts on each token alone and changes what the error signal points to.
- **Qwen3.5.** Its DeltaNet mixers amplify more (4.3–5.5%) and turn more (cosine 0.91–0.92) than its full-attention mixers (3.0–3.5%, 0.94–0.95).

## 6. Which tokens receive the largest gradients?

![position](figures/gradient_by_position.png)

**How to read it.**

- **The x-axis** is the position of the token in its text (log scale, grouped in bins 1, 2–3, 4–7, ...).
- **The y-axis** is the median gradient of the tokens in each bin. Each curve is divided by its own median so that the shapes at different depths can be compared.
- **Colours** are three depths: output, middle and input.

**What we see.**

- **At the output the curve is nearly flat** (first bin / last bin = 1.1–1.6). Each token's gradient there comes from its own prediction only. The slight excess at the start probably reflects predictions made with little context, which are harder.
- **At the input, early tokens dominate** (first bin / last bin = 5–13). Through attention, a token early in the text influences the predictions of every token after it, so the backward pass brings it the errors of all of them. The median gradient falls roughly as position^-0.41 along the text.

## 7. The loss itself

![loss](figures/loss.png)

**How to read it.** The mean next-token loss (nats per token) of each model on the 64 texts, against its number of parameters. Lower is better.

**What we see.**

- **Plausible values.** Losses lie between 2.54 and 3.83 nats per token and decrease with size within each family. This confirms that the full model, including its output layer, is used correctly.
- **Families are not directly comparable:** each counts tokens with its own tokenizer.

## Caveats

- **One loss, summed.** The loss is the summed next-token cross-entropy of each text. A mean over tokens would divide every gradient by the text length without changing any shape, ratio or cosine.
- **Gradients with respect to activations, not weights.** The weight gradients that training applies are built from these activation gradients and the forward activations, but they are not measured here.
- **Activation checkpointing.** Each decoder layer recomputes its activations during the backward pass, to fit in memory. The results are bit-identical to a plain backward pass; this was checked on four architectures.
- **The text is fixed.** Gradients depend on the text; the [corpora page](../corpora/README.md) repeats this measurement on other kinds of text.

## Data and reproduction

- `summary.csv` has one row per model with every number quoted above.
- **Raw per-token arrays (local, not versioned):** `runs/*_backward_*/models/*/backward.npz`. They hold ‖g‖, g·x̂, ‖x‖, the cosine between the gradients at successive sites, and the per-token loss.
- **To reproduce:** run `prenorm-backward --config configs/<config>.yaml`, then `prenorm-backward-report`.
