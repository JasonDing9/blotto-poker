# Training AlphaBlotto

AlphaBlotto is the bot behind the "vs computer" mode. It was trained from scratch with an AlphaZero-style self-play loop (the bot repeatedly plays games against itself and learns from the results): a small neural network guides a Monte Carlo tree search (a method that scores a move by simulating many possible continuations rather than by a fixed formula), the games it plays become the training data for the next network, and the cycle repeats. No human game records were used.

This document is the full account of what was tried and what was learned, including the experiments that failed, tied, or produced null results. It focuses on the Classic variant, which is the version that ships. A bot for the Category Registry variant was also prototyped (Section 3) but is not deployed.

## 1. The learning problem and the method

**The game.** Classic Blotto Poker is a hidden-information game: you cannot see your opponent's hand or the deck order. A game is roughly 50 per-player decisions deep, with 30+ legal actions at many turns. Because the state is only partially observable, the bot cannot search the true game tree directly.

**The search.** The bot uses Information-Set Monte Carlo Tree Search (ISMCTS), the hidden-information version of the tree search AlphaZero uses. It samples worlds consistent with the public game state (plausible guesses at the hidden cards), searches each, and aggregates, so it genuinely cannot see your hand. Within each search, node selection uses PUCT (the network's move probabilities as the prior plus an exploration bonus, the same rule AlphaZero uses), or plain UCB1 when running without the network. Two evaluators can be plugged into the search: a fast hand-written heuristic (a positional scoring function that rates a hand by its poker equity, not a game-tree search), and the neural network. Running the same search with the heuristic in place of the network gives a fixed yardstick to measure the network against. As a special case, once few enough cards remain that the position is fully observable, both players hand off to an exact alpha-beta endgame solver, so the very end of the game is played optimally.

**The network.** A shared trunk of three `Linear -> LayerNorm -> ReLU` blocks (hidden width 128) feeding two heads: a scalar value head (tanh, "who is winning") and a policy head (a distribution over the 267 possible actions in Classic). About 123k parameters at the default size. Later experiments add auxiliary heads (temporal-difference, per-lane) that are used only during training and discarded at export. The model runs client-side via ONNX.

**Two input encoders.** The first encoder (v1, 354 input dims) fed the network only raw rank and suit histograms. The second (v2, 431 input dims) adds 77 derived features: per-lane signals like max-rank-count, max-suit-count, is-monochrome, straight-possibility and straight-high-rank for both players, plus hand-histogram features. The v2 encoder cost only about 8% more parameters (113k to 123k) and mattered a lot, see gen0_v2 below.

**How self-play labels are made.** For every decision in a self-play game we record two targets: the value target is the eventual game outcome from that seat's point of view (loss, draw, win as -1, 0, +1), and the policy target is the MCTS visit-count distribution over legal actions at that state. A recurring theme: the "sharpness" of the policy labels is set by how many MCTS iterations per move were spent generating them. Sharper labels turned out to be the single most important lever.

**Generations.** gen0 is the bootstrap: the heuristic drives self-play and the network learns from it. gen1 onward is the AlphaZero crank: the current champion network drives the search to produce the next generation's data. A generation only advances if the new network is at least tied with the heuristic in full-strength mode at the self-play budget.

**Three evaluation metrics that disagree (the central methodological finding).** Models were judged three ways, and these three routinely diverge:
1. **Validation loss**: how well the network predicts on games held out from training (a standard measure of fit, but, as it turns out, not of playing strength).
2. **Win rate versus the heuristic**: the same search with the hand-written evaluator swapped in for the network, reported as a win percentage with confidence intervals (the range the true win rate most likely falls in, so real differences can be told from noise).
3. **Head-to-head, network versus network**, the only metric that still resolves once the heuristic baseline saturates.

Validation loss is not a faithful proxy for playing strength. A model could have the best validation loss yet play worse against the heuristic, or have worse value-side validation metrics yet play better in search. The reason, established repeatedly below, is that an MCTS leaf evaluator (the component that scores a position at the frontier of the search tree) cares about *ranking* states correctly, not about absolute calibration.

**Evaluation modes.** "nn-policy-only" uses the network for the search prior (the initial ranking of candidate moves that biases where the search looks) with heuristic rollouts (quick play-to-the-end simulations that estimate a position's value); "nn-value-only" uses the network to evaluate leaves with no rollouts (which buys 5 to 8 times more iterations per move); "nn-full" uses the network for prior, rollouts, and value; "nn-no-rollout" is the pure AlphaZero style, one network call per iteration and no rollouts.

**Engineering that made this possible.** Three prerequisites are worth calling out, because the program does not exist without them. First, the search was made fully asynchronous, so a network leaf evaluation (a few milliseconds) can overlap across tree branches instead of stalling the worker, while the heuristic path stays zero-cost. Second, the dataset encoder was rewritten to be two-pass and memory-mapped, which roughly halved peak memory and is what let the 200k and later 600k-game training runs fit at all. Third, the tournament harness was extended to pit two different networks against each other, which is the head-to-head metric the later comparisons depend on.

## 2. Classic variant, generation by generation

### gen0 (v1 encoder): the first attempt, mostly failed
Trained on 100k heuristic-driven games with the v1 encoder, generated at a light search budget (the medium setting, about 400 milliseconds per move). The value head was only directionally correct (correlation about 0.18 to 0.22) and too weak to replace the heuristic at leaves; network-driven rollouts were catastrophic because bad move suggestions compound over a long game. Win rates against the heuristic ranged from the low 20s (full strength) to roughly even (policy-prior only). Diagnosis: asking the value head to learn hand strength from raw histograms was too big a lift at this size and data volume.

### gen0_v2: the derived-feature encoder crosses the value threshold
Hypothesis: hand the value head some pre-computed features so it does not have to reinvent hand strength from scratch. The v1 encoder fed the network only raw card counts (which ranks and suits sit on each side); the v2 encoder adds computed summaries of those same cards, whether a side is all one suit, whether its cards could still complete a straight, its best pair and trip counts, and the same signals for the opponent. Same data and network size, only the input changed. Result: value correlation rose to +0.278, and, more importantly, its calibration became sign-correct and monotonic. (To check calibration, sort the positions into five buckets by the value head's predicted score and look at how often each bucket actually won: sign-correct and monotonic means the buckets it rated higher really did win more often, in order. That ranking, not the exact number, is what an MCTS leaf evaluator needs.) Value-only play at the hard budget jumped +14 points, the biggest single move so far, because the value head could finally read hand strength off the input instead of inferring it from raw counts. The policy head was still stuck. Key lesson: for a leaf evaluator, monotonic calibration matters more than raw correlation.

### The diagnostic ladder: why the policy head was stuck
Single-knob ablations on gen0 tried to crack the frozen policy loss: stronger policy-loss weight, bigger heads, a wider trunk, and turning off exploration down-weighting. All were duds. The decisive observation was that the plateau appeared on the *training* set too, so the model was not overfitting, it simply could not fit the labels. Conclusion: the root cause was label quality. At roughly 280 iterations per move, the MCTS policy posteriors were dominated by sampling noise. The fix had to come from sharper labels, not from architecture or loss tuning.

### Choosing the self-play budget
Before generating sharper labels, a large budget sweep decided which search setting should produce them. The finding: the hard evaluator only earns its deeper rollouts at roughly 1,500 milliseconds per move or more (the medium setting actually wins at lower budgets), so hard at 1,500 milliseconds was fixed as the self-play configuration. The sweep also surfaced two cautions that shaped later methodology: strength is not always transitive between settings, and doubling the move budget was oddly non-monotonic (a 2,500 to 5,000 millisecond jump gave a large gain while the intermediate steps were ties), an anomaly that stayed unexplained.

### gen0_h1500: sharper labels crack the plateau, gen1 unlocked
Hypothesis: generate labels with a much stronger search (the hard setting at about 1,500 milliseconds per move, roughly 1,160 iterations, about 4x sharper than gen0's 400 millisecond labels). Only the data sharpness changed. The policy validation metric dropped sharply within three epochs, confirming the plateau was a label-quality problem. Full-strength play against the heuristic jumped to the mid-50s percent with a confidence interval clearly above 50%, which crossed the threshold to unlock gen1. Caveat: the value head began to overfit with more epochs (an epoch is one full pass over the training data; overfitting means memorizing those games instead of generalizing), the best value checkpoint landing very early, and value-only play actually regressed at the hard budget, pointing at the next fix.

### gen0_h1500_200k: more data plus stronger regularization
Two changes: double the data and raise weight decay fivefold (weight decay is a standard regularization penalty that discourages overfitting). All metrics then improved monotonically, the per-checkpoint overfit asymmetry disappeared, and full-strength play reached about 60% against the heuristic at hard, the first network clearly stronger than the heuristic in the strongest mode. The policy head was slightly undertrained because stronger regularization slows convergence, which motivated a longer run. The deeper reason the value head needs this extra regularization is structural: it sees only one label per game (the final outcome) while the policy head sees one label per decision, roughly 80 times more signal on the same data, so the value head saturates and starts overfitting far earlier.

### gen0_h1500_200k_30ep: longer schedule, becomes the gen1 actor
Extending to 30 epochs closed the policy gap (the policy validation metric hit its lowest yet) while the already-converged value head held steady. Full-strength play reached about 64% against the hard heuristic. This model became the actor that generated gen1's self-play data. Lesson: cheap one-knob extension experiments are high yield.

### gen1: the biggest single jump, and a key surprise
Same recipe and size as its gen0 actor, only the data source changed: self-play driven by the gen0 network at full strength, producing labels roughly 2x sharper than the heuristic could reach. Full-strength play against the heuristic reached about 74%, a +10 point jump, the largest of any generation. The surprise: every value-side *validation* metric got slightly worse, yet value-only *play* got stronger. This is the ranking-not-calibration lesson made concrete: gen1's more contested state distribution makes outcomes intrinsically harder to predict in absolute terms, but the value head still ranks positions reliably. Also, the full-strength gain exceeded the sum of the two heads' individual gains, because a better policy prior steers which leaves get evaluated. This model was champion from late May to early June.

### gen1 at 50 epochs: a clean null result
Training gen1 for 50 epochs instead of 30 improved validation loss by 0.13% for 67% more compute. The learning-rate schedule sized for 30 epochs is near zero by the end, so the extra epochs just retrace a flat tail. Conclusion: 30 epochs is the right cutoff; the lever is more or better data, not more epochs.

### gen2: the paradox that launched the replay-buffer line
gen2 (self-play from gen1) had the lowest validation loss of any model, yet its value head appeared to regress against the fixed heuristic. But head-to-head it actually beat gen1. The resolution: gen2 specialized to exploit gen1's style at some cost to generic strength versus the heuristic. This is the clearest example of the three-metrics-disagree theme, and it triggered a long investigation into replay buffers. gen2 was not deployed, which also matches the original AlphaZero convention of promoting a new network only when it beats the champion by a clear margin (55% head-to-head), a bar gen2's rough tie with gen1 would not have cleared.

### The replay-buffer line
A replay buffer is the pool of past self-play games the next network trains on; this line of experiments varied what went into that pool and how much.
- **Balanced buffer (equal games from gen0, gen1, gen2):** a null result. Balancing state coverage alone did not recover the value head, and the per-generation slice was thin enough to overfit. (Later found to also use an off-standard training recipe, which confounded it.)
- **Full 600k buffer:** tripling the data recovered the value head, which for the first time beat gen1 on value-only play with non-overlapping confidence intervals. So the value head was fixed by data *scale*, not by coverage balancing. The policy head, however, regressed, which pointed at a training-recipe issue.
- **Recipe fix (45 epochs, standard recipe):** restoring the standard learning rate and batch size recovered full-strength play to match gen1 and won a clean A/B at the medium budget, though the gain washed out at the hard budget where extra search compensates. Champion not unseated.
- **Capacity scale-up (about 40x parameters):** refuted the idea that the network was too small. At equal iterations it merely tied the small network, and at a fixed move-time budget it lost because it could afford far fewer iterations. Capacity was already over-provisioned.
- **Synthesis:** four independent variations (buffer balance, data scale, recipe, capacity) all tied gen1 head-to-head at the hard budget within a few points. This looked like a structural ceiling at the deployed budget rather than a hyperparameter problem, with one unexplained residual: a roughly 5 point policy gap to gen1 that survived every variation.

### Smaller model and no-rollout: two more refutations
- **Half-size network:** the hope was that a smaller network would run enough extra iterations to win at fixed wall-clock. It did not. Per-call cost is dominated by fixed overhead (crossing the JavaScript-to-native boundary, allocation, dispatch) rather than the matrix multiply, so halving the model bought only about 11% more iterations, not enough to offset the drop in per-iteration quality. It lost head-to-head. The smaller-model direction was abandoned for the deploy path.
- **No-rollout (pure AlphaZero style):** dropping rollouts buys 3 to 5 times more iterations, but it lost to full-strength play, and lost to the heuristic by more than full-strength did. The value head was simply not accurate enough yet to carry leaf evaluation alone. An important corollary: iteration count is not a proxy for strength (the half-size model gained iterations and lost; no-rollout gained even more iterations and still lost). The binding constraint is value-head accuracy, not engine throughput.

### The policy-weight fix: pw2 becomes champion
Hypothesis: the scalar value loss dominates the shared trunk's gradient over the 267-dim policy loss, undertraining the policy head. Sweeping the policy-loss weight, a weight of about 2.0 gave the best of both heads. This was the first model to beat gen1 head-to-head with a confidence interval excluding 50%, and it confirmed that the stubborn 5 point policy gap was a recipe artifact, not a structural ceiling. At this point play against the heuristic saturated (tied with gen1 at about 73%), so head-to-head became the only resolving metric. This model was champion in early-to-mid June, and a policy weight of 2.0 became the baseline recipe.

### The data-ceiling experiments: every training-signal lever ties or fails
With the value head fixed by data scale and the policy head fixed by policy weight, the remaining question was whether a better *training signal* could push further. Six attempts:
1. **Root-Q value targets (replace the win/loss target with the search's own value estimate):** failed. Validation correlation shot up because the model learned to predict "what the search thinks," which is circular, but it lost head-to-head. This matches the literature's finding that the main value head should train on grounded outcomes, with search estimates used only as an auxiliary.
2. **Temporal-difference auxiliary heads** (extra training-only outputs that learn from the search's running value estimate at each step, not just the final win or loss): tied. They measurably shaped the trunk's features, but the effect was too small to resolve into playing strength at this data size.
3. **Per-lane outcome auxiliary head (predict who wins each lane):** marginal at best, a small significant edge at the medium budget but a tie at hard.
4. **Dropping gen0 data:** tied. The sharper gen1/gen2 labels traded off against gen0's broader state coverage, netting to zero.
5. **75 epochs instead of 45:** identical results, confirming the plateau is real and not a schedule artifact.
6. **Lanes plus TD combined:** metrics were worse, not tournamented.

Conclusion, confirmed across all of these: the ceiling is the training data itself. The only remaining lever was new data, that is, another turn of the self-play crank.

### gen3: the crank turns again, with diminishing returns
Self-play from the pw2 champion, retrained with a policy weight of 4.0 plus the per-lane auxiliary head. This produced the strongest model ever against the heuristic (about 76% at hard), but head-to-head it tied the pw2 champion. The AlphaZero loop still works, but the returns are diminishing at this scale: the earlier gen0-to-gen1 step was +10 points, and this step did not reproduce that head-to-head.

### Mulligan tuning: a first-mover bias, and a calibrated fix
Deciding whether to redraw the opening hand exposed a bias: the search's value estimate is asymmetric by seat (going first, the bot almost never thinks it is behind, so it rarely mulligans; going second, it almost always thinks it is behind, so it almost always mulligans). The fix was to use the network's raw value head directly (a single forward pass, no search), which is symmetric across seats, and set a threshold that yields about a 50% mulligan rate for both. This added a small but statistically significant edge (about +2 points at large sample size). A nice secondary finding: the starting hand matters less than you might expect, because so many cards are drawn later, and the raw value head is well calibrated on opening hands (it keeps quads, mulligans junk and low pairs).

### The deployed champion
The shipped bot is the gen3 model (policy weight 4.0, per-lane auxiliary head) plus the network-based mulligan, live since mid-June. At the hard budget it wins about 76% against the heuristic; head-to-head it is equivalent to the pw2 champion, marginally better against the heuristic.

## 3. Category Registry variant (prototyped, not deployed)

A parallel pipeline was built for the richer Registry variant (with mulligans, category burns, and longer games). Its bootstrap network showed a useful value head at the hard budget but a policy head that essentially did not learn, likely because its much larger input was being compressed into the same small trunk. An architecture experiment with a wider trunk and stronger policy gradient was in progress. The Registry bot never advanced past its bootstrap generation and is not deployed, which is why the site's bot page is Classic-only.

## 4. Cross-cutting lessons

- **Rollouts help most when search is shallow.** At a low budget, keeping heuristic rollouts is a large, significant win; at a high budget the advantage shrinks toward noise, because deeper trees compensate. Dropping rollouts only makes sense once the value head is strong enough, which it is not yet.
- **Iteration count is not a proxy for strength.** Two separate experiments (a smaller network, and no-rollout) bought many more iterations and both got weaker. Per-iteration quality is what matters.
- **Metrics disagree, so pick the right one.** Validation loss tracks the training distribution; win rate against the heuristic tracks a fixed but non-training distribution; head-to-head tracks the natural network-versus-network distribution. Once the heuristic is saturated, only head-to-head resolves. Use large samples (a few hundred games minimum) before trusting near-ties; an early apparent seat bias turned out to be sample noise.
- **Beware non-obvious tournament confounds.** Strength is not always transitive between configurations, symmetric ties do not always extrapolate to asymmetric matchups, and doubling the search budget was occasionally non-monotonic. These are why conclusions here lean on head-to-head with confidence intervals rather than single metrics.
- **Keep label quality homogeneous.** Generating self-play with more parallel workers than the machine can truly run in parallel silently softens the MCTS posteriors (weaker labels), which then confounds analysis. Label-generation settings were held constant for this reason.
- **The recipe was the biggest hidden confound.** Several early replay-buffer runs accidentally used off-standard training hyperparameters, which entangled the thing being tested with the recipe. Once caught (and once every run started recording its own config), the comparisons became clean. The lesson: log the exact training configuration with every run.
- **Capacity is over-provisioned in both directions.** A 40x larger network only tied per iteration; a half-size network lost per iteration. The chosen size is the right one for the deploy budget.
- **Where the ceiling is, and how this maps to the literature.** The value head was fixed by data scale, the policy head by gradient balance (policy weight). The remaining ceiling is the training data itself. This lines up with known results: grounding the value head on real outcomes (not search estimates), and denser auxiliary supervision as a partial efficiency win. The auxiliary-head experiments here reproduced the trunk-shaping effect but too weakly to break the data ceiling at this scale.

## 5. Champion lineage

1. gen0 (v1 encoder) then gen0_v2 (derived-feature encoder, calibrated value head)
2. gen0 with sharper labels (policy plateau cracked, gen1 unlocked)
3. gen0 with more data and stronger regularization, 30-epoch schedule (the gen1 actor)
4. **gen1**: champion in late May, about 74% against the heuristic, +10 points
5. **pw2** (full 600k buffer, standard recipe, policy weight 2.0): champion in early June, first to beat gen1 head-to-head
6. **gen3 plus network mulligan** (policy weight 4.0, per-lane auxiliary head): champion since mid-June, about 76% against the heuristic, equivalent to pw2 head-to-head

The full run-by-run detail, including exact metrics and per-checkpoint numbers, is kept privately; this document is the public summary of the method and findings.
