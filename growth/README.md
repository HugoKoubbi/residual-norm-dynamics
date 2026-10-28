# Why does the norm grow? A random walk, a constant amplitude, or exponential growth

In a pre-norm block x_(t+1) = x_t + F_t(Norm(x_t)) the update does not see ‖x_t‖: its size is set by the weights of block t. Write r_t = ‖x_t‖. Three simple laws:

| law | update | norm | dr/dt |
|---|---|---|---|
| random walk (random weights) | fixed size, orthogonal to x_t | r_t² = α + βt | ∝ 1/r (γ = −1) |
| constant amplitude (the same parameters in every block) | λ x_t/‖x_t‖, i.e. x_(t+1) = x_t (1 + λ/‖x_t‖) | r_t = r_0 + λt | constant (γ = 0) |
| exponential | proportional to r_t | r_t = r_0 e^(κt) | ∝ r (γ = 1) |

All three are dr/dt = c r^γ, solved by r_t = r_2 (1 + k (t − 2))^(1/(1−γ)). **Constant amplitude gives linear growth whatever the size of λ:** r_(t+1) = r_t + λ exactly, and the factor 1 + λ/r_t falls like 1 + 1/t. It looks exponential only over a stretch where λt ≪ r_t, i.e. where the norm barely changes. Exponential growth needs an update proportional to ‖x_t‖, which a pre-norm block cannot get from ‖x_t‖ itself: the output of the blocks must grow with depth, through their weights or the directions they receive.

Three kinds of networks are compared: the 13 untrained networks of `untrained/`, the 20 trained checkpoints, and **networks with constant parameters** built here from the trained checkpoints: every block replaced by one block k of the same checkpoint (k = L/4, L/2 and 3L/4), so that the same parameters act at every depth (2 checkpoints: GPT-2 124M, Qwen3 1.7B). The same is done with one block of the untrained network. The unchanged checkpoint is measured the same way as a check: its median norm matches the saved run to within 1e-07.

> ### Main findings
>
> 1. **Untrained: one random walk, no phases.** The best law dr/dt = c r^γ has γ = -1.00 to -0.70 (R² 1.000), and the random walk itself (γ = −1) has R² 0.994–1.000. Adding up orthogonal steps of the measured sizes gives the median norm to within 1.7%. The three phases of `stat/` are three chords of this one concave curve on a log scale: each fitted rate matches the random walk's rate over the same layers to within 2.1 points per layer in the middle and end phases (the start phase is faster in 3 of 13).
> 2. **Constant parameters: linear growth, as in x_(t+1) = x_t (1 + λ/‖x_t‖).** With one trained block applied L times, the norm increment is constant over the last third (std/mean 0.000–0.049), the update points along the token (cos(x, Δx) 0.91–1.00) and γ = 0.15–0.55. One untrained block applied L times does the same (γ = 0.15–0.20, cos 0.85–0.90).
> 3. **Trained: neither, growth faster than exponential on average.** γ = 0.75–2.70 in the 20 checkpoints. The constant-amplitude law fits with R² 0.68–0.91 and is worse than the best γ by 34–105 in AICc; the growth per layer does not fall like 1/t.
> 4. **λ ≥ ‖x‖ almost only in the first block** (growth ≥ 100% there in 18 of 20 trained checkpoints; elsewhere only in block 11 of GPT-2 124M (×2.09)). From block 2 on the growth per layer is 5–20% in median: λ ≪ ‖x‖. The exponential phases of the trained models come from updates that grow with depth: ‖Δx‖ is ×3.7–91.1 larger at block L−2 than at block 2.

## At a glance: initialisation, constant parameters, trained

![kinds](figures/kinds.png)

**How to read it.**

- One column per checkpoint measured all three ways (GPT-2 124M, Qwen3 1.7B). **Grey:** the same architecture with random weights (initialisation). **Blue:** the trained checkpoint with every block replaced by its block L/2 (thin: L/4 and 3L/4), so the same parameters act at every depth. **Orange:** the trained checkpoint.
- **The median norm itself** at every block input, from the embedding (t = 0) to the input of the final normalisation (t = L). **Top:** linear axes; a random walk bends down, a constant amplitude is a straight line, exponential growth bends up. **Bottom:** the same values on a log scale, where the small untrained norms are visible.

**What we see.**

- **Final values** (t = L): GPT-2 124M: 8 at initialisation, 960–2206 with constant parameters, 463 trained; Qwen3 1.7B: 211 at initialisation, 8891–23658 with constant parameters, 3538 trained. With constant parameters every block adds the same large length, so the norm ends above the trained one.
- **Three shapes.** Half-way from block 2 to L−1, the norm has done 59–63% of its growth at initialisation, 32–47% with constant parameters (50% for a straight line) and 4–16% after training. Constant parameters stay slightly below 50% because their increments still grow a little before settling (γ fitted on the second half: 0.05–0.40, section 3).
- **On the log scale** (bottom) the random walk looks like a fast start followed by slower and slower growth: that is what the three-phase fit of `stat/` cuts into phases (section 1).

## 1. Untrained networks: one random walk

![walk](figures/walk.png)

**How to read it.**

- **(a)** One untrained network: the median norm on a log scale, the three-phase fit of `stat/` (orange) and a random walk ‖x_t‖² = α + βt fitted to the same points (blue dashed).
- **(b)** Every untrained network and phase: the growth per layer of the fitted phase against the growth per layer of the random walk over the same layers. On the dashed diagonal the phase is just a piece of the random walk.
- **(c)** ‖x_t‖², rescaled between blocks 2 and L−1: a random walk is the dotted diagonal.

**What we see.**

- **On a log scale a random walk is a curve, not a line.** log‖x_t‖ = ½ log(α + βt) has slope β/(2(α + βt)), which falls like 1/(2t). Three straight segments follow it with three falling slopes: median 18%, 6% and 3% per layer here.
- **The middle and end rates are the random walk's,** within 2.1 points per layer in all 13 networks (b). The fitted walk has α = 0 in 13 of 13, so its rates depend only on the breakpoints, ln(τ_b/τ_a) / (2(τ_b − τ_a)): networks with the same breakpoints get the same values.
- **The start phase is faster than the random walk** by more than 3 points in 3 of 13 (SmolLM2 362M, Qwen2.5 494M, Qwen3 596M; up to 12 points). Without the constraint α ≥ 0, the line ‖x_t‖² = β (t − t0) reaches zero at t0 = 0.01–2.10 blocks; 0.77–2.10 in these three, 0.01–1.01 in the others. A walk that effectively starts after block 0 grows fastest at the start, which the fit with α ≥ 0 cannot follow.
- **‖x_t‖² is the straight line you expected** (c): the random walk has R² 0.994–1.000 on log r, and the best γ is -1.00 to -0.70.
- **Why not exactly −1:** the steps are not exactly of fixed size (the median ‖Δx‖² changes by ×0.98–1.59 from block 2 to block L−2). Adding up orthogonal steps of the *measured* sizes, ‖x_t‖² = ‖x_2‖² + Σ ‖Δx_s‖², reproduces the median norm to within 1.7% in every network. The same sum misses the trained norms by 25–82%.

## 2. Constant parameters: linear growth

![tied](figures/tied.png)

**How to read it.**

- One panel per checkpoint. Coloured: the network with every block replaced by its block k, so the same parameters act at every depth. Grey dashed: one untrained block applied L times. Black: the unchanged checkpoint.
- The median norm divided by its value at block 2, on **linear** axes: linear growth is a straight line.

**What we see.**

- **Close to straight lines once the first few blocks are past** for every repeated block, trained or not (growth from block 2 to L−1: ×6.7–37.2); the increments settle (section 3: γ fitted on the second half is close to 0).
- **The trained networks curve upwards** (×3.9–137.2 for the same checkpoints).

![tied summary](figures/tied_summary.png)

**How to read it.** One dot per network, bars: medians. (a) The spread of the increments ‖x_(t+1)‖ − ‖x_t‖ over the last third (0 = every step adds the same length). (b) cos(x_t, Δx_t) over the last third (1 = the update points along the token). (c) The cosine between each token and its text's mean direction at block L−1 (1 = all tokens share one direction).

**What we see.**

- **(a, b) The constant-amplitude model holds:** constant increments (std/mean 0.000–0.049) along the token (cos 0.91–1.00), against 0.49–0.55 and 0.42–0.46 in the trained networks.
- **(c) A shared direction is not needed:** at block L−1 the tokens' cosine with their text's mean direction is 0.39–1.00. The update is nearly parallel to each token (b) whether or not the tokens of a text share one direction.

## 3. Trained networks: neither law

![exponent](figures/exponent.png)

**How to read it.**

- Left three panels: each step t → t+1 inside blocks 2 to L−1 is a point: the increase of the median norm against the median norm (log-log, both divided by the norm at block 2). A law dr/dt = c r^γ is a straight line of slope γ (black references: −1, 0, +1).
- Right: the γ of the best law of that family, fitted to each network's median norm.

**What we see.**

- **Untrained: slope −1** (γ = -1.00 to -0.70).
- **Constant parameters: slope 0** (γ = 0.15–0.55); fitted on the second half only, γ = 0.05–0.40: the increment settles after the first blocks.
- **Trained: positive slopes,** γ = 0.75–2.70: in median the growth per layer *increases* with the norm. The law with γ = 0 has R² 0.68–0.91 against 0.956–1.000 for the best γ (AICc worse by 34–105); pure exponential growth (γ = 1) has R² 0.87–0.99. None reaches the three phases of `stat/` (R² ≥ 0.996), because the trained curve is fast, then slow, then fast.

## 4. The growth per layer, λ/‖x‖

![relative](figures/relative.png)

**How to read it.**

- One line per network: ‖x_(t+1)‖/‖x_t‖ − 1 of the median norm in every block, the first one included (log-log). In the constant-amplitude model this is λ/‖x_t‖: λ ≫ ‖x‖ is a value far above 1 (dotted).
- Dashed: a decay like 1/t, which a constant λ and a random walk both give; exponential growth is flat.

**What we see.**

- **Above 1 in the first block:** it multiplies the norm by ×2.0–34.9 in 18 of 20 trained checkpoints (it shrinks it in SmolLM3 3.1B ×0.77). Later blocks reach 100% only in block 11 of GPT-2 124M (×2.09); the largest growth after block 0 is 24–109% per model, the median over blocks 2 to L−2 5–20%.
- **Constant parameters and random weights fall like 1/t:** log-log slope -1.15 to -0.65 (constant parameters) and -1.14 to -0.92 (untrained) over blocks 2 to L−2.
- **Trained: much slower decay or none,** slope -0.49 to 1.00 instead of about −1, although ‖x‖ grows ×3.9–137.2. With a constant λ the relative growth would fall in proportion: the updates themselves grow, ×3.7–91.1 in size from block 2 to block L−2.

## Caveats

- **These are decoders,** not encoders: every token attends only to the tokens before it. The constant-amplitude law nevertheless describes them once the parameters are constant.
- **A repeated trained block is not a network trained with shared weights.** It shows what constant parameters do to the norm in a pre-norm block, not what such a network would learn; a weight-tied model trained from scratch would be the stronger test.
- **Only 2 checkpoints were rebuilt with constant parameters** (GPT-2 124M, Qwen3 1.7B): the measurement stopped when the machine ran short of memory. `prenorm-growth --measure` adds the others.
- Medians over the tokens of the 64 WikiText texts, position 0 excluded; laws fitted on blocks 2 to L−1, as in `stat/`.

## Data and reproduction

`prenorm-growth` reads the per-token arrays of the trained and untrained runs and of the latest `runs/*_tied/` directory (20261028-145721_tied); `prenorm-growth --measure` rebuilds the networks with constant parameters first (one process per checkpoint, models up to `--max-params` billion parameters, stopping when the free memory falls below `--min-free-memory`). `growth_summary.csv`: every network with its fitted γ, the R² and AICc of the three laws and the statistics of section 2.
