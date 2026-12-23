# Do Learning Algorithms Collude?

**Q-learning, no-regret learning, and algorithmic market making in repeated pricing games**

> **Last updated:** December 20, 2026
> **Status:** All seven phases complete: benchmarks, Calvano replication, no-regret tournament, commitment, market making, collusion detection, and the final write-up, plus a cross-play extension for market making. See [Next steps](#6-next-steps).
> **Paper:** [paper/paper.pdf](paper/paper.pdf), 10 pages ([LaTeX source](paper/paper.tex)).
> **Extended technical report:** [paper/findings.md](paper/findings.md), with every table, robustness check, and caveat.
> **Notebooks:** [notebooks/](notebooks/), with the headline results from saved outputs plus a fixed-seed quick replication (about 20 s).

---

## Key figures

**Firms would choose the algorithm that colludes.** Each cell is the row algorithm's average profit gain against the column algorithm: 0 is competitive, 1 is joint monopoly. No-regret learners (Hedge, Exp3, swap-regret, FTPL) price competitively against each other. Q-learners collude with each other (Δ = 0.83), and Q-learning is the best response to every rival.

![Algorithm tournament: profit gain of each algorithm against each rival](figures/phase3_tournament.png)

**Q-learners sustain high prices with punishments.** After one firm is forced to cut its price for one period, its rival undercuts in the next period. Both prices then climb back to the collusive level within about 10 periods (averaged over 1,000 sessions).

![Impulse response to a forced one-period price cut](figures/phase2_impulse_response.png)

---

## Abstract

When competing firms hand pricing to self-learning algorithms, can those algorithms learn to keep prices above competitive levels without communicating? We replicate Calvano et al. (AER, 2020): two Q-learning agents in a repeated logit duopoly reach a profit gain of Δ = 0.847 (paper: 0.849) and punish deviations. We also find that their strategies are not equilibria: an informed rival could raise its profit by 16%.

Swapping in no-regret learners (Hedge, Exp3, swap-regret, FTPL) eliminates collusion. Theory predicts this: every coarse correlated equilibrium of the game is near-competitive. Yet when firms choose their algorithm, Q-learning is a dominant strategy. A firm that *commits* to a fixed price distribution produces supra-competitive prices against any no-regret learner, with no threats at all.

Finally, we recast the game as two market makers quoting spreads. Q-learning dealers again collude (Δ ≈ 0.85) at every tick size. Here external regret no longer rules out collusion, but swap regret still does. No-regret dealers settle on the most profitable Nash equilibrium, whose spread shrinks with the tick. Pairing one Q-learning dealer with one no-regret dealer restores competition only at coarse ticks. At fine ticks, the no-regret dealer undercuts the Q-learner's wide quotes and spreads stay supra-competitive.

Last, we take the regulator's view. Computing both firms' swap regret from observed prices detects collusive outcomes almost perfectly (AUC 0.998 in Bertrand, 0.96 in market making). But auditing only one firm fails against commitment, and a 10–20% error in the regulator's demand model can push false positives above 50%.

---

## 1. Motivation

Pricing on platforms, in retail, and in financial markets is increasingly set by algorithms that learn from data. Antitrust law targets *agreements* and *communication*, not outcomes. If algorithms can learn to sustain high prices on their own, the existing legal framework may not reach them. Regulators in the US and EU are actively asking whether, and how, to audit pricing algorithms.

The academic literature since Calvano et al. has turned this into a question about **learning guarantees**:

- **Swap regret as an audit test.** Hartline, Long & Zhang (2024) propose auditing a seller's *calibrated* (swap) regret. A seller whose prices are close to best responses to the market conditions it faces passes; one sustaining supra-competitive prices cannot. Hartline, Wang & Zhang (2025) argue that external regret alone is too weak a standard. Chassang & Ortner (2023) review the wider regulatory process (detection, burden of proof, "safe" screening tests), including AI-driven collusion.
- **One-sided guarantees are not enough.** Arunachaleswaran, Collina, Kannan, Roth & Ziani (ITCS 2025) show that when one firm deploys a no-regret algorithm and its rival optimizes against it, high prices can arise without threats. Deploying an algorithm is a form of commitment.
- **Market makers and tick size.** Cartea, Chang & Penalva find that learning market makers can extract rents and that tick size matters. Dou, Goldstein & Ji (NBER, 2025) find similar results for reinforcement-learning speculators. Christie & Schultz (1994) documented Nasdaq dealers avoiding odd-eighth quotes, which kept spreads wide.
- **Punishment is not the only route.** Hansen, Misra & Pai (2021) show that simple bandit pricing algorithms that ignore their rival's price can also reach supra-competitive prices, because their price experiments become correlated.

This project connects these threads to the theory of correlated equilibria, no-regret learning, and Stackelberg commitment in one reproducible simulation study.

---

## 2. Objective, research questions, and pivots

**Main objective.** Determine *when* learning algorithms produce supra-competitive prices and *which* properties of the algorithm (regret guarantee, commitment, information) decide it. Then test whether a regulator could tell from data.

### Research questions and answers so far

| # | Question | Answer so far |
|---|---|---|
| 1 | **Replication.** Do Q-learning agents reach supra-competitive prices with reward-and-punishment behavior? | **Yes**: Δ = 0.85 with punishments, matching the paper. But the learned strategies are exploitable, not equilibria. |
| 2 | **Regret type.** Does the kind of regret guarantee (external vs. swap) decide whether collusion emerges? | **In logit Bertrand, no.** Every CCE is near-competitive, so any vanishing-regret learner prices competitively. **In market making, yes**: external regret permits collusive outcomes (in theory), swap regret does not. |
| 3 | **Commitment.** Can commitment against a no-regret learner produce high prices without threats? | **Yes.** A fixed price distribution against any no-regret learner makes both firms beat Nash (learner Δ ≈ 0.80, committer 0.10–0.19). |
| 4 | **Market making.** Do learning market makers sustain wide spreads, and how does tick size matter? | **Q-learners collude at every tick.** No-regret dealers play the best grid Nash equilibrium. Large ticks keep spreads wide, and small ticks help takers only when dealers don't collude. One no-regret dealer against a Q-learner restores competition at coarse ticks only. |
| 5 | **Detection.** Can a regulator who sees only prices separate collusive from competitive pairs using measured regret? | **Yes, if it audits both firms and knows demand.** Two-firm swap regret flags 95–100% of collusive outcomes with few false alarms, from as little as 100 periods of settled play. Single-firm audits miss commitment, and a misspecified demand model breaks the threshold. |

### Pivots made during the project

1. **Equilibrium test (Phase 2).** We set out to replicate the paper's equilibrium check and found it is a *one-shot* deviation test. We added an exact best-response solver (policy iteration on the 225-state MDP). The result became a new finding: only 0.2% of sessions are true equilibria.
2. **Regret question reframed (Phase 3).** The plan asked whether external vs. swap regret decides collusion. The LP showed every CCE of the logit game is near-competitive, so the distinction is moot there. We reframed it as *vanishing vs. non-vanishing* regret and carried the external-vs-swap question to the market-making game, where it turns out to matter.
3. **From "do they collude?" to "which algorithm would firms choose?" (Phase 3).** We added FTPL and an algorithm-choice meta-game. That revealed Q-learning as a dominant strategy even though no-regret learners don't collude.
4. **Commitment modeled as a fixed distribution (Phase 4).** Instead of modeling the optimizer's full dynamic response to a learner, we restricted the optimizer to a fixed price distribution, which cannot threaten by construction. We solved its best commitment exactly with a Stackelberg LP. Learners split between tied prices at exact indifference, so we added a robustness margin.
5. **Market-making design (Phase 5).** Random payoffs (informed vs. uninformed takers) required generalizing the simulation kernel to outcome tables. Q-learning's exploration rate had to be scaled with the grid size (∝ m⁻³), because with Calvano's fixed rate no session converged at the finest tick.
6. **What counts as collusion (Phase 6).** A fixed profit-gain cutoff would call large-tick markets collusive even though their high spreads are a Nash equilibrium. We instead label an outcome collusive only if no correlated equilibrium could produce it, and judge the regret test against that label. We also broadened the planned swap-regret classifier into a comparison of audit designs (two firms vs. one, swap vs. external regret) and added the regulator's demand-model error, which turned out to matter most.

---

## 3. Methodology

### 3.1 Environments

- **Logit Bertrand duopoly** (Calvano baseline): a_i = 2, c_i = 1, a_0 = 0, μ = 0.25, and a 15-point price grid spanning slightly below Nash to slightly above monopoly.
- **Market making:** two dealers quote half-spreads on a tick grid (1/2, 1/4, 1/8, 1/16), and one taker arrives per period and trades at the best quote (ties split).
  - With probability 0.3 the taker is informed: she trades only if the price will move against the dealer by more than the spread, and the dealer loses.
  - Otherwise she is uninformed and trades with probability e^(−s/2).
  - The competitive (zero-profit) half-spread is 0.34; the monopoly half-spread is 2.0.
- **Main metric: profit gain** Δ = (π − π^Nash) / (π^monopoly − π^Nash). Δ = 0 is competitive, Δ = 1 is full collusion. For market making, π^Nash = 0 (the zero-profit benchmark).

### 3.2 Learning algorithms

| Algorithm | Feedback | Guarantee |
|---|---|---|
| Q-learning (Calvano et al.) | own realized profit; state = last period's prices | none (can sustain punishment strategies) |
| Hedge | full information (counterfactual profit of every price) | no external regret |
| Exp3 | bandit (own realized profit only) | no external regret |
| Blum–Mansour swap-regret | full information | no swap regret |
| FTPL | full information | no external regret |
| Commit | none: plays a fixed distribution | — |

Rewards are scaled to [0, 1] so that regret bounds apply. Regret (external and swap) is measured for every agent from realized play.

### 3.3 Theoretical benchmarks

- **Stage-game equilibria** on and off the grid.
- **ε-CCE / ε-CE linear programs.** Time-averaged play by learners with regret ε is an ε-CCE (external) or ε-CE (swap), so an LP gives the largest profit gain consistent with any measured regret. This serves as a prediction and as a check on every session.
- **Exact best responses** to learned Q-learning strategies (policy iteration), which measure exploitability.
- **Stackelberg commitment LPs** (Conitzer & Sandholm multiple-LP method) for the optimal fixed distribution against a best-responding learner.
- **Meta-game Nash equilibria** over algorithms (`nashpy`).
- **Regret audits.** A regulator's regret statistics depend on play only through the joint distribution of price pairs, so they can be recomputed under any (including misspecified) demand model. ROC curves are measured against an outcome label: average profit gain above every correlated equilibrium, plus 0.05.

### 3.4 Experiments

| Phase | Experiment | Scale |
|---|---|---|
| 1 | Continuous and grid benchmarks; grid-size sensitivity | analytic |
| 2 | Calvano replication: profit gains, cycles, impulse responses, equilibrium checks; α × β and δ sensitivity | 1,000 sessions + 10,000 (α × β grid) + 6,500 (δ sweep) |
| 3 | Tournament: 5 algorithms × 5, 2M periods; meta-game; learning-rate and horizon robustness | 1,500 sessions + robustness sweeps |
| 4 | Commitment LPs; Commit vs. each learner; meta-game with Commit | 1,000 sessions |
| 5 | Market making: 4 algorithms × 4 tick sizes (self-play), Q-learning exploration robustness, 10M-period horizon check | 2,233 sessions, up to 95M periods each |
| 6 | Regret audit on every session above (Phases 3–4 re-run from their seeds), plus a δ sweep; ROC; observation-window and demand-misspecification checks | 6,733 sessions + 160 recorded |

---

## 4. Results and findings

### 4.1 Benchmarks (Phase 1)

| Benchmark | Continuous | On the grid |
|---|---:|---:|
| Bertrand–Nash price | 1.4729 | 1.4665 |
| Monopoly price | 1.9250 | 1.9314 |
| Profit per firm, Nash | 0.2229 | 0.2202 |
| Profit per firm, monopoly | 0.3375 | 0.3375 |

The continuous values match the paper. **The grid has two pure Nash equilibria** (1.4665 and 1.5052). The upper one already gives Δ ≈ 0.12 without any collusion, so discretization alone can look slightly collusive. Figure: [figures/phase1_benchmarks.png](figures/phase1_benchmarks.png).

### 4.2 Q-learning agents collude, but their strategies are not equilibria (Phase 2)

The impulse-response figure is shown under [Key figures](#key-figures).

| | Calvano et al. (2020) | This replication |
|---|---:|---:|
| Average profit gain Δ | 0.849 | **0.847** ± 0.007 |
| Constant price / 2-cycle / longer cycle | 64% / 24% / 12% | 60% / 28% / 12% |
| Forced deviations that are unprofitable | > 95% | 96% |
| "Equilibrium" share (paper's one-shot check) | 50.5% | 48.5% |
| Δ across the α × β grid | 0.70 – 0.90 | 0.70 – 0.89 |
| Δ at δ = 0.35 / grim-trigger δ threshold | 0.16 / ≈ 0.40 | 0.17 / 0.39 |

- **New finding: the learned strategies are exploitable.** Under an exact best-response test, only **0.2%** of sessions are Nash equilibria of the repeated game.
- **How much an informed rival could gain:** **16%** more discounted profit on average, using multi-period deviations into states the agents rarely explored. We confirmed this by direct simulation.
- **Where exploitability concentrates:** it is highest exactly where collusion is learned (16–19% for δ ≥ 0.7).

<p align="center"><img src="figures/phase2_delta.png" width="49%" alt="Profit gain vs discount factor"> <img src="figures/phase2_profit_gain.png" width="49%" alt="Distribution of profit gains"></p>

### 4.3 No-regret learners don't collude, but firms would choose the algorithm that does (Phase 3)

The tournament heatmap is shown under [Key figures](#key-figures).

- **Theory.** Every CCE (and CE) of the discretized logit game has Δ ≤ **0.117**, the upper grid Nash equilibrium. Vanishing regret of either kind rules out collusion.
- **Simulation.** No-regret pairs reach Δ between −0.02 and 0.04. Q-learning pairs collude (0.83), and mixed pairings settle near the upper equilibrium.
- **Meta-game.** Q-learning is the best response to every rival algorithm, so the unique equilibrium is both firms using Q-learning and colluding.
- **Regret signature.** Colluding Q-learners carry about **7%** per-period regret, versus < 0.3% for no-regret learners. No session exceeds its regret-implied bound, and even mis-tuned no-regret learners never exceed Δ = 0.21.

<p align="center"><img src="figures/phase3_regret_frontier.png" width="49%" alt="Profit gain vs measured regret with the eps-CCE frontier"> <img src="figures/phase3_price_dynamics.png" width="49%" alt="Self-play price dynamics"></p>

### 4.4 Commitment produces high prices without threats (Phase 4)

![Commitment against learning algorithms: predicted vs realized profit gains](figures/phase4_commitment.png)

- **Both firms beat Nash with no threats.** The optimal commitment mixes 1.66 and 1.70, holding the learner's best response at 1.58. Against all five learners, the learner earns Δ ≈ **0.80** and the committer 0.10–0.19, matching the LP.
- **Exact commitments are fragile.** At exact indifference, learners split between near-tied prices and the committer's gain falls to the Nash level, so a margin is needed.
- **Regret reveals the committer, not the learner.** The committer carries about 6% regret; the learner carries almost none.
- **Meta-game with Commit.** Committing is the best response to every no-regret rival. Every equilibrium is supra-competitive: either both firms use Q-learning (0.83), or one commits and the other learns (0.19 / 0.81).

### 4.5 Learning market makers (Phase 5)

![Dealer profit gain and best quote vs tick size](figures/phase5_market_making.png)

| Tick | Best grid Nash Δ | Max Δ over CEs | Max Δ over CCEs | Q-learning Δ (half-spread) | Hedge / Swap-regret Δ (half-spread) |
|---|---:|---:|---:|---:|---:|
| 1/2 | 0.82 | 0.82 | 0.82 | 0.85 (1.15) | 0.82 (1.00) |
| 1/4 | 0.55 | 0.55 | 0.66 | 0.87 (1.25) | 0.55 (0.75) |
| 1/8 | 0.24 | 0.24 | 0.73 | 0.85 (1.21) | 0.24 (0.50) |
| 1/16 | 0.15 | 0.15 | 0.73 | 0.84 (1.18) | 0.15 (0.44)* |

\*Swap-regret reaches 0.15 with a 10M-period horizon (0.205 at 2M). The competitive half-spread is 0.34.

- **External vs. swap regret matters here.** In quote competition with fine ticks, some coarse correlated equilibria have Δ up to 0.73, while every correlated equilibrium is capped at the best grid Nash equilibrium. It is the structure of a first-price procurement auction (Feldman, Lucier & Nisan, 2016). Swap regret is the informative audit statistic in this market.
- **Q-learning dealers collude at every tick size.** They quote half-spreads around 1.2 (Δ ≈ 0.85) whether that is 2 ticks or 19, even though they learn only from noisy realized trades.
- **No-regret dealers play the most profitable grid Nash equilibrium.** They don't exploit the extra room external regret allows. Exp3 converges slowly from above (0.28 at 2M periods, 0.21 at 10M).
- **Tick size helps competitive markets only.**
  - Large ticks sustain wide spreads as a Nash equilibrium (Δ = 0.82 at tick 1/2).
  - With no-regret dealers, shrinking the tick cuts the half-spread takers pay from 1.00 to 0.44 and raises volume by 32%.
  - With Q-learning dealers, it changes nothing.
  - Finer ticks slow convergence for every algorithm.
- **No Christie–Schultz pattern.** Colluding Q-learners do not avoid odd ticks (47–51% of quotes on odd ticks); their collusion is a wide band of spreads, not a coarser grid. Distribution figure: [figures/phase5_spreads.png](figures/phase5_spreads.png).
- **Regret bounds hold.** Across all 1,833 market-making sessions checked, play never violates its ε-CCE or ε-CE bound.

**Cross-play: one Q-learning dealer against one no-regret dealer.** Is a single no-regret dealer enough to break Q-learning collusion?

![Q-learning against a no-regret dealer: each dealer's profit gain and the best quote vs tick size](figures/phase5_crossplay.png)

| Tick | Rival | Q-learner Δ | Rival Δ | Best half-spread | Rival's self-play half-spread |
|---|---|---:|---:|---:|---:|
| 1/2 | Hedge / Exp3 / Swap-regret | 0.82 | 0.82 | 1.00 | 1.00 |
| 1/4 | Hedge / Exp3 / Swap-regret | 0.53–0.54 | 0.49–0.51 | 0.72 | 0.74–0.75 |
| 1/8 | Hedge | 0.30 | 0.47 | 0.62 | 0.50 |
| | Exp3 | 0.41 | 0.93 | 0.89 | 0.56 |
| | Swap-regret | 0.38 | 0.68 | 0.75 | 0.50 |
| 1/16 | Hedge | 0.45 | 0.83 | 0.84 | 0.44 |
| | Exp3 | 0.41 | 0.98 | 0.90 | 0.54 |

100 sessions per cell, run for the Q-learner's convergence horizon. Swap-regret is not run at tick 1/16, where it would take about 40 hours.

- **At coarse ticks, yes.** At ticks 1/2 and 1/4, every pairing ends at the best grid Nash equilibrium, as in no-regret self-play.
- **At fine ticks, no.** The Q-learner keeps quoting wide (0.93–1.36). The no-regret dealer quotes inside it and wins most orders. Takers pay 0.62–0.90, between competition (0.44–0.56) and Q-learning collusion (1.18–1.21).
- **The no-regret dealer collects the rent.** It earns Δ = 0.47–0.98 with almost no regret (0.2–1.0%). The Q-learner earns 0.30–0.45 with 1.6–6.4% regret, far below the Δ ≈ 0.73 its optimal commitment could guarantee against a no-swap-regret rival (Deng, Schneider & Sivan, 2019). No session exceeds its regret-implied bound (0 violations in 1,100).
- **Q-learning is no longer dominant.** Against a Q-learner at fine ticks, a dealer earns more with Exp3 than with Q-learning (0.93–0.98 vs. 0.84–0.85). Against Exp3, Q-learning is still better. Restricted to these two algorithms, the game is one of anti-coordination, and its pure equilibria are still supra-competitive.
- **A single-firm audit would miss it.** Only the Q-learner carries regret, so auditing the no-regret dealer, which profits most, would clear the market. This is the same pattern as commitment.

### 4.6 Detecting collusion from measured regret (Phase 6)

![Each session's profit gain against the larger of the two firms' swap regret](figures/phase6_regret_vs_gain.png)

A regulator who sees both firms' prices and knows demand computes each firm's swap regret and flags the market if the larger one exceeds 1% of monopoly profit per period. We applied this test to all 6,733 sessions from Phases 2–5, labeling an outcome collusive if its profit gain exceeds what any correlated equilibrium allows (by 0.05).

| Audit statistic | Bertrand AUC | TPR / FPR | Market making AUC | TPR / FPR |
|---|---:|---:|---:|---:|
| Larger of the two firms' swap regret | **0.998** | 0.95 / 0.02 | **0.960** | 1.00 / 0.22 |
| Larger of the two firms' external regret | 0.998 | 0.94 / 0.01 | 0.957 | 1.00 / 0.22 |
| One firm's swap regret (chosen at random) | 0.861 | 0.72 / 0.01 | 0.962 | 1.00 / 0.19 |

- **Regret separates collusion from competition by orders of magnitude.** Colluding Q-learners carry regret of 11% of monopoly profit per period (39–80% in market making), while no-regret learners in Bertrand stay below 0.3%. No session's profit exceeds what its measured regret allows (0 violations in 600 exact LP checks).
- **Audit both firms.** In every commitment session the learning firm has essentially zero regret, so a single-firm audit clears it. The committer carries 7.5% regret, and the two-firm test flags all 1,000.
- **External regret does as well as swap regret here.** None of our algorithms steers toward the collusive coarse correlated equilibria that only swap regret rules out.
- **Errors are borderline cases.**
  - All missed collusion comes from myopic Q-learners at Δ ≈ 0.17–0.31.
  - In market making, false alarms come from Exp3 dealers that are still converging (179 of 273).
  - Another 82 false alarms are Q-learners at the coarsest tick. They use punishment strategies, but the tick-size Nash equilibrium already gives high spreads, so their outcome isn't labeled collusive.
- **Little data, but the right model.** Once play has settled, 100 observed periods classify as well as 100,000. But if the regulator's demand model is off by 10–20% (differentiation, costs, the informed-trader share), the ranking survives (AUC 0.88–0.999) while false positives at a fixed threshold rise to 20–72%.

![ROC curves and the effect of a misspecified demand model](figures/phase6_roc.png)

---

## 5. Discussion and limitations

**What the pieces add up to.**
- **Collusion comes from algorithms whose regret doesn't vanish.** Q-learning sustains high prices with punishment strategies, and those show up as about 3–7% per-period regret.
- **Guarantees don't decide which algorithm firms deploy.** No-regret algorithms are competitive in self-play, but they don't win the algorithm-choice game: firms prefer Q-learning or commitment, both of which lead to high prices.
- **The right audit statistic depends on the market.** In logit Bertrand, external and swap regret are equally informative. In dealer markets, which behave like auctions, only swap regret rules out collusive outcomes.
- **Market design is no substitute for an audit.** Tick-size reform lowers costs only when dealers are already competitive. At fine ticks, even one competitive dealer doesn't discipline a Q-learning rival.
- **A regret audit works, with caveats.** It must cover both firms (commitment, and a no-regret dealer undercutting a Q-learner, both fool single-firm audits), and its threshold is only as reliable as the regulator's demand model.

**Limitations.**
- **Learning design drives results.** Exploration and learning rates matter, so sensitivity analyses are reported with every headline number.
- **Discretization** creates extra equilibria. Grid and continuous benchmarks are reported side by side.
- **"Collusion" has several mechanisms:** threats (Q-learning), commitment (Phase 4), or discretization (large ticks). Each result states which one it shows.
- **Simulations show what *can* happen, not what real firms do.** The market-making model is stylized (one taker per period, a single informed-trade size).
- **The detection test assumes the regulator observes settled play and both firms' prices.** It does not model firms that game the audit, for example algorithms designed to keep measured regret low while steering toward collusive coarse correlated equilibria.

---

## 6. Next steps

*As of December 20, 2026:*

- [x] **Phase 1, benchmarks:** logit demand, Nash/monopoly prices (continuous and grid), profit-gain metric
- [x] **Phase 2, Calvano replication:** profit gains, impulse responses, sensitivity, exact equilibrium checks
- [x] **Phase 3, no-regret tournament:** Hedge, Exp3, swap-regret, FTPL; CCE/CE bounds; meta-game
- [x] **Phase 4, commitment:** Stackelberg commitment against learners; meta-game with commitment
- [x] **Phase 5, market making:** spreads, tick size, taker costs, convergence, odd-tick clustering
- [x] **Phase 5 extension, cross-play:** one Q-learning dealer against Hedge, Exp3, and swap-regret dealers at every tick size, checked against Stackelberg and one-sided CCE bounds
- [x] **Phase 6, detection:** two-firm vs. single-firm regret audits, ROC against an outcome label, observation-window and demand-misspecification checks
- [x] **Phase 7, write-up:**
  - A 10-page LaTeX paper ([paper/paper.pdf](paper/paper.pdf)) covering motivation, theory recap, replication, extensions, detection, and limitations.
  - The extended technical report ([paper/findings.md](paper/findings.md)), now complete.
  - Two executed notebooks with fixed seeds.
  - This README now leads with the tournament heatmap and the impulse-response plot.
- **Possible extensions:**
  - Punishment and impulse-response analysis for colluding dealers.
  - A faster swap-regret kernel; the 40-quote grid dominates Phase 5 runtime, and it would allow the skipped swap-regret cross-play cell at tick 1/16.
  - The full dealer meta-game, which needs the no-regret cross-pairings (such as Hedge against Exp3).
  - An adversarial audit: algorithms that minimize measured regret while steering toward collusive CCEs, to test when swap regret's extra power matters.
  - Threshold calibration under an *estimated* demand model.

---

## 7. Tech stack and how it is built

**Stack:**
- **Python 3.11+**, with a project-local virtual environment (`uv` or `venv`).
- **NumPy** for arrays.
- **SciPy:** `linprog` with HiGHS for the equilibrium and commitment LPs, sparse solvers for policy evaluation, and `brentq` for benchmarks.
- **Numba:** compiled, parallel simulation kernels.
- **nashpy:** meta-game equilibria.
- **matplotlib:** figures, with a shared style in `src/plotting.py`.
- **pytest:** 106 tests.
- **Jupyter** (`nbconvert`, `ipykernel`): executed, reproducible notebooks.
- **LaTeX** (`pdflatex`, natbib, booktabs): the paper.

**How it is built.**
- **Environments.** `src/env/` defines each stage game as a dataclass that produces payoff tables on a grid: deterministic for Bertrand, and outcome tables plus probabilities for market making.
- **One compiled match kernel.** `src/agents/match.py` plays any algorithm (or a fixed distribution) against any other, period by period, and tracks external and swap regret, action frequencies, and Q-learning convergence. Bandit learners see realized profits, and full-information learners see expected counterfactual profits.
- **Parallel sessions.** `prange` runs sessions in parallel, shuffled for load balance.
- **Reproducibility.** Each session has its own seed, so results reproduce exactly and don't depend on thread count. 1,000 Calvano sessions (about 1.9 billion periods) run in about 15 s on 16 cores.
- **Analysis layer.**
  - `metrics.py`: limit cycles, impulse responses, and exact best responses via sparse policy iteration.
  - `equilibria.py`: ε-CCE/CE LPs.
  - `commitment.py`: Stackelberg LPs.
  - `tournament.py`: batch runner, cross-play matrices, and the meta-game.
  - `detection.py`: regret computed from the joint distribution of play, regret-implied frontiers, and ROC.
- **Experiments.** Each script in `experiments/` saves raw per-session results (`results/*.npz`), headline numbers (`results/*_summary.json`), and figures. `--plot-only` regenerates the summaries and figures from saved results.
- **Tests.** The tests check benchmarks against the paper and compiled kernels against plain-Python reference implementations, including Q-learning on random payoffs. They also check regret measurement against NumPy recomputation, LP properties, and that parallel runs match serial ones.

### Repository structure

```
learning-algo-collusions/
├── src/
│   ├── env/
│   │   ├── bertrand.py        # logit demand, Nash/monopoly benchmarks
│   │   └── market_making.py   # dealers quoting spreads, informed and uninformed takers
│   ├── agents/
│   │   ├── qlearning.py       # Numba-compiled Calvano Q-learning
│   │   ├── hedge.py           # multiplicative weights (full information)
│   │   ├── exp3.py            # bandit feedback
│   │   ├── swap_regret.py     # Blum–Mansour no-swap-regret reduction
│   │   ├── ftpl.py            # follow the perturbed leader
│   │   └── match.py           # compiled loop: any algorithm vs. any other, regret tracking, stochastic payoffs
│   ├── simulate.py            # Calvano multi-session runner + per-session analysis
│   ├── metrics.py             # profit gain, limit cycles, impulse responses, best-response checks
│   ├── equilibria.py          # pure Nash, (eps-)CCE and CE linear programs
│   ├── commitment.py          # Stackelberg commitment LPs
│   ├── tournament.py          # batch runner, cross-play matrix, meta-game Nash
│   ├── plotting.py            # shared figure style
│   └── detection.py           # regulator's regret audit: regret from joint play, frontiers, ROC
├── experiments/               # one script per phase (phase1_…, phase2_…, …, phase6_detection.py)
├── figures/                   # generated figures
├── results/                   # per-session results (.npz) and headline numbers (.json)
├── tests/                     # 106 tests
├── notebooks/
│   ├── 01_headline_results.ipynb    # headline tables and figures from results/ (no simulation)
│   └── 02_quick_replication.ipynb   # small fresh runs of every phase with fixed seeds (~20 s)
├── paper/
│   ├── paper.tex, paper.pdf   # 10-page paper
│   └── findings.md            # extended technical report
└── README.md
```

### Getting started

```bash
uv venv && source .venv/bin/activate        # or: python -m venv .venv
pip install -e ".[dev]"
pytest                                       # 106 tests (~10 s)
python experiments/phase1_benchmarks.py      # benchmark tables + figure
python experiments/phase2_baseline.py        # 1,000-session replication (~30 s)
python experiments/phase2_sensitivity.py     # α × β grid and δ sweep (~7 min on 16 cores)
python experiments/phase3_tournament.py      # algorithm tournament (~15–30 min)
python experiments/phase3_sensitivity.py     # learning-rate and horizon robustness (~15–30 min)
python experiments/phase4_commitment.py      # commitment LPs, simulations, meta-game (~6 min)
python experiments/phase5_market_making.py   # market making across tick sizes (~2 h)
python experiments/phase5_crossplay.py       # Q-learning vs. no-regret dealers (~1 h; resumes if interrupted)
python experiments/phase6_detection.py       # regret audit over all sessions (~35 min; re-runs Phases 3–4)
```

All experiments use fixed seeds and reproduce exactly. Every simulation script accepts `--plot-only`.

```bash
pip install -e ".[notebooks]"                # Jupyter, for the notebooks
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
cd paper && pdflatex paper && pdflatex paper # rebuild the paper (figures come from ../figures)
```

---

## References

- Arunachaleswaran, E. R., Collina, N., Kannan, S., Roth, A., & Ziani, J. (2025). Algorithmic collusion without threats. *ITCS 2025*.
- Blum, A., & Mansour, Y. (2007). From external to internal regret. *Journal of Machine Learning Research*, 8, 1307–1324.
- Calvano, E., Calzolari, G., Denicolò, V., & Pastorello, S. (2020). Artificial intelligence, algorithmic pricing, and collusion. *American Economic Review*, 110(10), 3267–3297.
- Cartea, Á., Chang, P., & Penalva, J. Algorithmic collusion in electronic markets: The impact of tick size. Working paper.
- Chassang, S., & Ortner, J. (2023). Regulating collusion. *Annual Review of Economics*, 15, 177–204.
- Christie, W. G., & Schultz, P. H. (1994). Why do NASDAQ market makers avoid odd-eighth quotes? *Journal of Finance*, 49(5), 1813–1840.
- Conitzer, V., & Sandholm, T. (2006). Computing the optimal strategy to commit to. *Proceedings of the 7th ACM Conference on Electronic Commerce*, 82–90.
- Dou, W. W., Goldstein, I., & Ji, Y. (2025). AI-powered trading, algorithmic collusion, and price efficiency. NBER Working Paper 34054.
- Deng, Y., Schneider, J., & Sivan, B. (2019). Strategizing against no-regret learners. *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*.
- Feldman, M., Lucier, B., & Nisan, N. (2016). Correlated and coarse equilibria of single-item auctions. *WINE 2016*, LNCS 10123, 131–144.
- Glosten, L. R., & Milgrom, P. R. (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. *Journal of Financial Economics*, 14(1), 71–100.
- Hansen, K. T., Misra, K., & Pai, M. M. (2021). Frontiers: Algorithmic collusion: Supra-competitive prices via independent algorithms. *Marketing Science*, 40(1), 1–12.
- Hartline, J. D., Long, S., & Zhang, C. (2024). Regulation of algorithmic collusion. *Proceedings of the Symposium on Computer Science and Law (CSLAW '24)*, 98–108. arXiv:2401.15794.
- Hartline, J. D., Wang, C., & Zhang, C. (2025). Regulation of algorithmic collusion, refined: Testing pessimistic calibrated regret. *CSLAW '25*. arXiv:2501.09740.
