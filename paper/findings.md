# Do Learning Algorithms Collude? Q-Learning, No-Regret Learning, and Algorithmic Market Making

*Extended technical report. The 10-page paper ([paper.pdf](paper.pdf)) summarizes it; this report has every table, robustness check, and derivation. Every number below can be regenerated with the scripts in `experiments/` (see the Reproducibility section).*

---

## Abstract

We replicate the central result of Calvano, Calzolari, Denicolò and Pastorello (2020): two independent Q-learning agents that set prices in a repeated logit-demand duopoly learn supra-competitive prices and sustain them with punishments. Over 1,000 sessions at the paper's baseline, the average profit gain is Δ = 0.847 (paper: 0.849). We also reproduce the paper's cycle frequencies, deviation statistics, impulse responses, sensitivity results, and equilibrium-check statistics. We show that the paper's equilibrium test is a one-shot deviation check: under an exact best-response test, only 0.2% of sessions are Nash equilibria of the repeated game, and an informed rival could raise its discounted profit by 16% on average. We then replace Q-learning with no-regret learners (Hedge, Exp3, a Blum–Mansour no-swap-regret learner, and FTPL). Linear programming shows that every coarse correlated equilibrium of the discretized game has a profit gain of at most 0.117, so vanishing regret of either kind rules out collusion on average. In a tournament of all algorithm pairings, no-regret learners price competitively against each other and against Q-learning (Δ ≤ 0.12), and no session violates the regret-implied bound. Q-learning pairs collude while carrying about 7% per-period regret. Yet in the meta-game where firms choose their algorithm, Q-learning is a dominant strategy, and the unique equilibrium is collusive (Δ = 0.83). Finally, a firm that commits to a fixed price distribution against a no-regret learner (the Stackelberg LP solution) produces supra-competitive prices without threats: the learner earns Δ ≈ 0.80 and the committer 0.10–0.19. The committer carries regret comparable to a colluding Q-learner, and the learner carries almost none. Adding commitment to the menu makes committing the best response to every no-regret rival, and all equilibria of the expanded meta-game remain supra-competitive. In a market-making version of the game, where two dealers compete on quoted spreads with adverse selection, Q-learning dealers again collude (Δ ≈ 0.85 at every tick size). Here, unlike in logit Bertrand, external regret no longer rules out collusion: with fine ticks some coarse correlated equilibrium has Δ = 0.73, while every correlated equilibrium is capped at the best grid Nash equilibrium. No-regret dealers converge to that equilibrium, whose profit gain falls from 0.82 to 0.15 as the tick shrinks from 1/2 to 1/16. Smaller ticks lower taker costs under competitive dealers but not under colluding ones. When one Q-learning dealer faces one no-regret dealer, play reaches the best grid Nash equilibrium at coarse ticks. At fine ticks, though, the Q-learner keeps quoting wide and the no-regret dealer undercuts it: spreads stay 20–90% above no-regret self-play, and the no-regret dealer earns most of the rent while carrying almost no regret. Finally, a regulator who computes both firms' swap regret from observed prices detects collusive outcomes with AUC 0.998 in Bertrand and 0.96 in market making. Auditing only one firm fails against commitment, and the test is sensitive to errors in the regulator's demand model.

## 1. Introduction

Pricing on platforms, in retail, and in financial markets is increasingly set by algorithms that learn from data. Antitrust law targets *agreements* and *communication*, not outcomes. If algorithms can learn on their own to keep prices high, existing law may not reach them. Calvano, Calzolari, Denicolò and Pastorello (2020) showed that this is possible: two independent Q-learning agents in a repeated logit Bertrand duopoly learn prices well above the competitive level and sustain them with reward-and-punishment strategies, without any communication. Hansen, Misra and Pai (2021) show that punishment is not the only route: simple bandit pricing algorithms that ignore their rival's price can also reach supra-competitive prices, because their price experiments become correlated.

The literature since has recast the question in terms of **learning guarantees**. An algorithm has *no external regret* if, in hindsight, no fixed price would have done better on average. It has *no swap regret* if no price-by-price replacement rule ("whenever I charged *a*, charge *b* instead") would have done better. Time-averaged play of no-external-regret learners converges to the set of coarse correlated equilibria (CCE), and play of no-swap-regret learners to the set of correlated equilibria (CE). These guarantees suggest both an explanation and a remedy:

- **Explanation.** If an algorithm has vanishing regret, its long-run outcomes are limited to what the CCE (or CE) set allows. Collusion then requires either that the equilibrium set contains collusive outcomes or that the algorithm's regret does not vanish.
- **Remedy.** Hartline, Long and Zhang (2024) propose auditing a seller's calibrated (swap) regret as a regulatory test, and Hartline, Wang and Zhang (2025) argue that external regret is too weak a standard. Chassang and Ortner (2023) review how such screening tests fit into the wider process of regulating collusion.
- **A caveat.** Arunachaleswaran, Collina, Kannan, Roth and Ziani (2025) show that one-sided guarantees are not enough: when one firm deploys a no-regret algorithm and its rival optimizes against it, high prices can arise without threats.

This report connects these threads to the theory of correlated equilibria, no-regret learning, and Stackelberg commitment in one reproducible simulation study. We ask five questions:

1. **Replication.** Does the Calvano result replicate, and are the learned strategies actually equilibria of the repeated game? (Section 3)
2. **Regret type.** Does the kind of regret guarantee (external vs. swap) decide whether collusion emerges, and which algorithm would a firm choose to deploy? (Section 4)
3. **Commitment.** Can a firm that commits to a fixed price distribution produce high prices against a no-regret learner, without threats? (Section 5)
4. **Market making.** Does the phenomenon carry over to dealers competing on quoted spreads, and how does tick size matter? (Section 6)
5. **Detection.** Can a regulator who observes only prices separate collusive from competitive outcomes using measured regret? (Section 7)

**Main findings.** Q-learning collusion replicates closely, but the learned strategies are almost never equilibria (0.2% of sessions) and an informed rival could gain 16%. In the logit duopoly every CCE is near-competitive, so all vanishing-regret learners price competitively. Yet Q-learning is a dominant strategy when firms choose algorithms, and a fixed commitment produces supra-competitive prices for both firms against any learner. In the market-making game the external-vs.-swap distinction becomes real: some CCEs allow wide spreads that every CE rules out. Q-learning dealers collude at every tick size, while no-regret dealers settle on the best grid Nash equilibrium. One no-regret dealer breaks Q-learning collusion at coarse ticks, but at fine ticks it free-rides on the Q-learner's wide quotes, and spreads stay supra-competitive. Finally, a two-firm regret audit detects collusion reliably, single-firm audits fail against commitment, and errors in the regulator's demand model are the main practical risk. Section 8 discusses what these results mean together and their limitations.

---

## 2. Environment and Benchmarks

### 2.1 Stage game

Two firms sell differentiated products under logit demand (Calvano et al., Sec. II.A):

$$q_i(p) = \frac{e^{(a_i - p_i)/\mu}}{\sum_j e^{(a_j - p_j)/\mu} + e^{a_0/\mu}}, \qquad \pi_i(p) = (p_i - c_i)\, q_i(p).$$

The baseline has $a_i = 2$, $c_i = 1$, $a_0 = 0$, and $\mu = 0.25$.

**Bertrand–Nash prices** solve each firm's first-order condition $p_i = c_i + \mu / (1 - q_i(p))$. Each firm's best response is the unique root of a strictly increasing function, and best responses have slope below one, so Gauss–Seidel best-response iteration converges to the unique equilibrium.

**Monopoly prices** maximize joint profit. The first-order conditions imply a common markup $m$ across firms satisfying $m(1 - Q(m)) = \mu$, where $Q$ is total inside-good demand. The left-hand side is strictly increasing, so the root is unique.

**Profit gain.** Following the paper, outcomes are normalized as

$$\Delta = \frac{\bar\pi - \pi^N}{\pi^M - \pi^N},$$

where $\bar\pi$ is the average per-firm profit, so that Δ = 0 is the one-shot Nash outcome and Δ = 1 is joint-profit maximization.

### 2.2 Price grid

The learning agents choose from $m = 15$ equally spaced prices on $[p^N - \xi(p^M - p^N),\; p^M + \xi(p^M - p^N)]$ with $\xi = 0.1$, i.e. from 1.4277 to 1.9702 in steps of 0.0387.

**Table 1. Benchmarks (baseline parameters).**

| Benchmark | Continuous | On the 15-point grid |
|---|---:|---:|
| Bertrand–Nash price | 1.4729 | 1.4665 |
| Monopoly price | 1.9250 | 1.9314 |
| Profit per firm, Nash | 0.2229 | 0.2202 |
| Profit per firm, monopoly | 0.3375 | 0.3375 |
| Market share per firm, Nash | 0.4714 | 0.4721 |
| Market share per firm, monopoly | 0.3649 | 0.3623 |

The continuous values match the paper.

**Discretization creates a second equilibrium.** The stage game restricted to the grid has two symmetric pure-strategy Nash equilibria, at 1.4665 and 1.5052, one on each side of the continuous Nash price. Measured against the continuous benchmarks, these equilibria have profit gains of −0.024 and +0.117. This matches the paper's statement that "Δ ≈ −2% if the Nash price is approximated by defect, whereas Δ ≈ 12% if it is approximated by excess." So agents that settle on the upper grid equilibrium would show a profit gain of about 0.12 without any collusion. The number of grid equilibria is not monotone in the grid size (two for m ∈ {5, 10, 15, 20, 30, 40, 100}, one for m ∈ {25, 50}), so results that depend on the competitive benchmark should be checked against grid-based benchmarks as well. All Q-learning profit gains below are also reported against grid benchmarks (lowest-profit grid equilibrium and grid joint-profit maximum); the difference at the baseline is under 0.01.

*Figure: `figures/phase1_benchmarks.png`.*

---

## 3. Replicating Calvano et al. (2020)

### 3.1 Algorithm

Each firm runs independent tabular Q-learning. The state is last period's price pair (225 states), and there are 15 actions. After each period, the firm updates the entry for the action it took,

$$Q_i(s, a_i) \leftarrow (1-\alpha)\,Q_i(s, a_i) + \alpha\big[\pi_i + \delta \max_{a} Q_i(s', a)\big].$$

Exploration is ε-greedy with $\varepsilon_t = e^{-\beta t}$. Q-matrices are initialized at the discounted payoff of each action against a uniformly randomizing rival, $Q_{i,0}(s, a_i) = \sum_{a_j} \pi_i(a_i, a_j) / ((1-\delta)\, m)$, in every state. A session stops when neither firm's greedy action has changed in any state for 100,000 consecutive periods (cap: $10^9$ periods). Baseline parameters: α = 0.15, β = 4×10⁻⁶, δ = 0.95.

**Implementation and verification.** The learning loop is compiled with Numba and parallelized across sessions; each session seeds its own RNG, so results are reproducible regardless of thread scheduling. The compiled kernel is tested draw-for-draw against a plain-Python reference implementation (Numba reproduces NumPy's legacy Mersenne Twister), both for a fixed number of periods and through convergence. As a further consistency check, each firm's learned Q-value for its greedy action on the limit cycle agrees with the exact value of the learned strategy profile. A 1,000-session baseline run takes about 11 seconds on 16 cores.

### 3.2 Outcomes in the limit

After convergence, both firms follow their greedy strategies deterministically, so play settles into a limit cycle. All outcomes are averaged over the cycle.

**Table 2. Baseline replication (1,000 sessions; paper values from Calvano et al., Table 1 and Sec. IV).**

| Statistic | Paper | This replication |
|---|---:|---:|
| Share of sessions converged | "nearly all" | 1.000 |
| Average profit gain Δ | 0.849 | 0.847 (95% CI ± 0.007) |
| Std. dev. of Δ across sessions | 0.112 | 0.110 |
| Limit cycle of length 1 | 0.643 | 0.597 |
| Limit cycle of length 2 | 0.238 | 0.284 |
| Limit cycle of length ≥ 3 | 0.119 | 0.119 |
| Equilibrium on path, one-shot check (both firms) | 0.505 | 0.485 |
| Average Q-loss on path | 0.002 | 0.0016 |
| Average Q-loss, all states | 0.018 | 0.0178 |
| Deviation to static best response unprofitable | > 0.95 | 0.961 |

The average price on the limit cycle is 1.791, compared with 1.473 (Nash) and 1.925 (monopoly). The median profit gain is 0.87, and the 10th and 90th percentiles are 0.69 and 0.98. Measured against grid benchmarks, the average profit gain is 0.851.

Sessions take 1.85 million periods on average to converge (range 1.17M–3.17M). The paper does not report convergence time at the baseline. It reports about 850,000 periods at the midpoint of its grid (α = 0.125, β = 10⁻⁵), where exploration is shorter; we find 926,000 there (Section 3.5).

*Figure: `figures/phase2_profit_gain.png`.*

### 3.3 Impulse responses

Following the paper (Sec. IV.B), we take each converged session, start from a state on its limit cycle, and force one firm to charge its static best response to the rival's current price for one period. Both firms then follow their learned strategies. For sessions with cycles, deviations start from every point on the cycle and are averaged, so each session contributes one observation.

Averaged over all 1,000 sessions, prices start at 1.791. In the deviation period, the deviating firm cuts its price to 1.610. In the next period the rival punishes, cutting to 1.560 (a 13% cut, matching the paper's Table 2), and the deviating firm also prices low (1.578). Prices then return gradually to the pre-shock level. The rival's average price is back within 1% of the gap to Nash after about 10 periods; most of the recovery happens within 5–7 periods, as in the paper. In 89% of sessions the rival's price in the period after the deviation is below what it would have charged without the deviation. In 96% of sessions, the deviation lowers the deviating firm's discounted profit (mean change −0.18 in discounted-profit units).

*Figure: `figures/phase2_impulse_response.png`.*

### 3.4 Are the learned strategies an equilibrium?

The paper checks equilibrium play by computing, for each firm, a "true" Q-matrix given the rival's limit strategy. The paper describes this as "a system of linear equations." A linear system arises only if the firm's own behavior after the first period is also held at its learned strategy. The resulting test asks whether a **one-period** deviation from the learned strategy, followed by a return to it, is profitable. Our implementation of this test reproduces the paper's numbers closely (Table 2: 48.5% vs. 50.5% of sessions in "equilibrium"; Q-loss 0.0016 vs. 0.002 on path and 0.0178 vs. 0.018 over all states).

Nash equilibrium of the repeated game requires more: no strategy at all, including multi-period deviations, may do better. Because the rival's learned strategy depends only on last period's prices, a firm's best response to it is the solution of a 225-state deterministic Markov decision problem, which we solve exactly by policy iteration. A learned strategy is a best response on path if its value equals the optimal value at every state on the limit cycle.

**Table 3. Exact best-response analysis (baseline, 1,000 sessions).**

| Statistic | Value |
|---|---:|
| Both firms best-respond on path (Nash equilibrium) | 0.2% |
| Both firms best-respond in all states (subgame perfect) | 0.0% |
| Firms (out of 2,000) best-responding on path | 6.3% |
| Mean gain to an informed firm from best-responding (on path) | 16.0% |
| Median / 90th percentile of that gain | 15.8% / 28.7% |

The one-shot test misses profitable deviations that take several periods and pass through states where the firm's *own* learned strategy is poor. Two examples:

- **Session 1, firm 0.** The firms sit at grid prices (12, 11). Permanently cutting price by one grid step, to (11, 11), raises the firm's discounted profit by 5.4%, because the rival's strategy keeps charging 11 at that state. A one-period cut looks unprofitable only because the firm's own learned strategy at (11, 11) responds badly.
- **Session 0, firm 0.** The firms alternate between two price pairs. The best response steers play in two periods to an off-path state, (7, 13), where the rival keeps charging the second-highest price while the firm undercuts it, forever. This raises the firm's discounted profit by 28%.

We confirmed both by direct forward simulation of the price paths, independently of the MDP solver. A unit test with a hand-built strategy that passes the one-shot check but fails the exact check guards the distinction.

**Interpretation.** The paper concludes that "once the learning process is completed, there is very little scope for exploiting the algorithms, no matter how smart the opponent is." Our replication supports a narrower claim. The learned strategies are robust to the one-period price cuts that the impulse-response analysis studies, and that robustness is what sustains supra-competitive prices between two Q-learners. They are, however, far from mutual best responses. An opponent who knew the rival's learned strategy, including its behavior at rarely visited states, could exploit it substantially. With ν ≈ 20 exploratory visits per state–action cell at the baseline, off-path Q-values remain imprecise, and the learned strategies inherit that imprecision. The deviations that exploit them are multi-period and lead off path, so the agents' own exploration rarely discovers them.

This matters for later phases. Algorithms with stronger optimality guarantees, such as no-swap-regret learners, may not leave such opportunities. A sophisticated firm facing a Q-learner may also prefer to exploit it rather than collude, which is the commitment logic of Arunachaleswaran et al. (2025) that Phase 4 studies.

### 3.5 Sensitivity to α, β, and δ

**Learning rate and exploration.** We ran 100 sessions in each cell of a 10 × 10 grid with α ∈ {0.025, 0.05, …, 0.25} and β ∈ {0.2, 0.4, …, 2.0} × 10⁻⁵ (δ = 0.95), covering the paper's grid. All 10,000 sessions converged.

**Table 4. Sensitivity over the α × β grid (cell means).**

| Statistic | Paper | This replication |
|---|---|---|
| Average profit gain Δ | "ranges from 70 percent to 90 percent" | 0.70 – 0.89 |
| Periods to convergence | "about 400,000" (little exploration) to "several millions" | 535,000 – 3.77 million |
| Periods at grid midpoint (α = 0.125, β = 10⁻⁵) | about 850,000 | 926,000 |
| Equilibrium share, one-shot check | rises with exploration (Fig. 2) | 0% – 76%; 58% in the most-exploring column vs. 10% in the least |
| Q-loss on path | "in no point of the grid does it exceed 1.2 percent" | at most 0.87% |
| Equilibrium share, exact best response | — | at most 2% in any cell |
| Gain to an informed rival from best-responding | — | 6% – 24% |
| Deviation to static best response unprofitable | punishment "over the entire grid" | 44% – 99% of sessions |

The profit gain is high across the grid. It is highest with slow learning and long exploration (0.89 at α = 0.05, β = 0.2 × 10⁻⁵) and lowest with fast learning and long exploration (0.70 at α = 0.25, β = 0.2 × 10⁻⁵). Under the paper's one-shot check, equilibrium play is far more common when exploration is long, as the paper reports. Under the exact check, it is rare everywhere: no cell exceeds 2%. Exploitability rises with the learning rate, from 8% on average at α = 0.025 to 21% at α = 0.25. The least exploitable cell (α = 0.025, β = 2 × 10⁻⁵, 6%) is also the one where punishments are weakest: the static best-response deviation is profitable in 56% of its sessions. With slow learning and little exploration, the agents end up with less elaborate strategies that are harder to exploit but also enforce less. Across cells, the correlation between Δ and the one-shot equilibrium share is 0.33. The paper reports 0.12, but its figure may be computed across sessions rather than cells, so the two are not directly comparable.

*Figure: `figures/phase2_alpha_beta.png`.*

**Discount factor.** We ran 500 sessions at each of δ ∈ {0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.5, …, 0.9, 0.95, 0.99}, holding α = 0.15 and β = 4 × 10⁻⁶.

| δ | 0 | 0.1 | 0.2 | 0.3 | 0.35 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 0.95 | 0.99 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Δ | 0.21 | 0.21 | 0.19 | 0.16 | 0.17 | 0.16 | 0.21 | 0.27 | 0.38 | 0.50 | 0.72 | 0.84 | 0.94 |
| Exact equilibrium share | 7.8% | 1.6% | 5.4% | 11.8% | 7.8% | 9.6% | 4.4% | 0.4% | 0.4% | 0.2% | 0.4% | 0.2% | 0.0% |
| Gain to informed rival | 1.0% | 1.4% | 1.9% | 2.2% | 3.0% | 3.5% | 6.5% | 11.7% | 16.1% | 17.8% | 16.1% | 16.3% | 18.6% |

(95% CIs on Δ are ± 0.005–0.015.) This reproduces the paper's Figure 3 and its quantitative statements. Δ falls smoothly as δ decreases, reaching 0.17 at δ = 0.35 (paper: "a modest 16 percent"). It then rises slightly as δ falls further, to 0.21 at δ = 0 (the paper's "paradox," which it attributes to δ also changing the effective learning rate). For low δ, Δ stays above 0.117, the profit gain of the upper grid equilibrium, consistent with the paper's remark that discretization alone would yield about 12%. Grim-trigger strategies with grid-Nash reversion sustain the grid monopoly price for δ ≥ 0.395 (paper: "about 40 percent").

Exploitability follows δ closely. For myopic agents (δ ≤ 0.4) the learned strategies are near-static and close to best responses (gains of 1–4%). Exploitability rises with the profit gain and plateaus around 16–19% for δ ≥ 0.7, which is where collusive strategies are learned. More collusion comes with more complex, and more exploitable, strategies.

*Figure: `figures/phase2_delta.png`.*

### 3.6 Summary of Phase 2

1. **The replication succeeds.** Our numbers match the paper on profit gains, cycle frequencies, Q-loss, deviation profitability, impulse responses, convergence times, the α × β pattern, and the δ curve, including the low-δ uptick and the grim-trigger threshold.
2. **The paper's equilibrium claim rests on a one-shot deviation test.** Under an exact best-response test, the learned strategies are almost never a Nash equilibrium of the repeated game, at the baseline (0.2%) or anywhere on the α × β grid (at most 2%).
3. **The learned strategies are exploitable.** An informed rival could raise its discounted profit by 16% on average at the baseline, and by 6–24% across the grid. Exploitability is highest exactly where collusion is learned (δ ≥ 0.7). The collusive outcome between two Q-learners is robust, but it is not equilibrium behavior in the game-theoretic sense. That makes the next question, whether learners with formal regret guarantees collude, more pointed.

---

## 4. No-Regret Learners and the Algorithm Tournament

### 4.1 Theory: what no-regret learning allows in this game

Let $\varepsilon_i$ be firm $i$'s average external regret over $T$ periods, measured in rewards scaled to [0, 1] (profit divided by the largest profit on the grid). Then the empirical joint distribution of play is an $\varepsilon$-coarse correlated equilibrium (CCE) of the stage game: no firm could have gained more than $\varepsilon_i$ per period by committing to any single price in hindsight. If swap regret is at most $\varepsilon_i$, the empirical distribution is an $\varepsilon$-correlated equilibrium (CE). Because joint profit is linear in the distribution, the largest profit gain consistent with given regret levels is a linear program over the $\varepsilon$-CCE (or $\varepsilon$-CE) polytope. For the CE, we linearize the swap-regret constraint with one auxiliary variable per recommendation.

Three properties of the discretized baseline game pin down the answer.

1. **Dominance solvability.** Iterated elimination of strictly dominated prices (three rounds) leaves exactly the two grid Nash prices, {1.4665, 1.5052}. The game is log-supermodular: the cross-differences of log profit are positive everywhere on the grid.
2. **Exact equilibrium sets.** The most collusive CCE puts all its mass on the upper grid Nash equilibrium (Δ = 0.117), and the least collusive on the lower one (Δ = −0.024). The CE bounds are identical. **In this game, every CCE, and therefore every CE, has a profit gain between −0.024 and 0.117.** External regret is already enough to rule out collusion; the stronger swap-regret guarantee adds nothing at ε = 0.
3. **Approximate equilibria.** The largest profit gain over ε-CCEs rises steeply with ε:

| ε (per-period regret, share of max profit) | 0 | 0.001 | 0.005 | 0.01 | 0.02 | 0.05 | 0.10 |
|---|---|---|---|---|---|---|---|
| Max Δ, ε-CCE | 0.117 | 0.152 | 0.283 | 0.408 | 0.533 | 0.764 | 0.934 |
| Max Δ, ε-CE | 0.117 | 0.152 | 0.283 | 0.400 | 0.533 | 0.764 | 0.934 |

Two learners with vanishing regret must end up near competitive prices on average. A Q-learning pair with Δ ≈ 0.85 must have per-period regret of roughly 7% of maximum profit for at least one firm. These are statements about time averages over the whole horizon. They constrain the last-iterate behavior only insofar as the final window is itself low-regret.

This sharpens the project's original question. Hartline, Long and Zhang (2024) propose auditing sellers' calibrated (swap) regret, and Hartline, Wang and Zhang (2025) argue that external regret alone is too weak a standard. In logit Bertrand competition on this grid, the two coincide. (They do not in the market-making game of Section 6.) The relevant distinction is between learners with **vanishing** regret and learners whose regret stays bounded away from zero, like Q-learning.

### 4.2 Algorithms

| Algorithm | Feedback | Guarantee | Learning rate (horizon T, m = 15 prices) |
|---|---|---|---|
| Hedge | full information (counterfactual profits; requires knowing demand) | external regret ≤ √(T ln m / 2) | η = √(8 ln m / T) |
| Exp3 | bandit (own realized profit only) | expected external regret ≤ √(2 T m ln m) | η = √(2 ln m / (m T)), loss-based estimator |
| Swap-regret | full information | swap regret ≤ m × Hedge bound (Blum–Mansour) | η = √(8 ln m / T) per copy |
| FTPL | full information | expected external regret O(√(m T)) | Uniform[0, √(m T)] perturbations |
| Q-learning | bandit, conditions on last prices | none | Calvano baseline (α = 0.15, β = 4×10⁻⁶, δ = 0.95) |

All algorithms share one compiled simulation loop. It is tested against a plain-Python reference for Q-learning, against NumPy recomputation for every reported regret and profit statistic, and against known behavior (each learner finds a near-best response to a fixed rival; Hedge's regret stays within its theoretical bound; the Blum–Mansour learner has low swap regret against a mixed rival).

Regret is computed identically for every algorithm from realized play, as a regulator with knowledge of demand could: the reward of price b in period t is the profit the firm would have earned charging b against the rival's actual price. For Q-learning this ignores the rival's dynamic response. That is the standard definition, and it is exactly what makes Q-learning's collusion visible as regret.

### 4.3 Tournament results

Each of the 15 unordered pairings (including self-play) was played in 100 independent sessions of T = 2,000,000 periods. Profit gains are measured over the final 200,000 periods; full-horizon values, which include the learning phase, are given where relevant. All 95% confidence intervals on cell means are ≤ ±0.02.

**Table 5. Profit gain Δ of the row algorithm against the column algorithm (final 10% of periods).**

| | Q-learning | Hedge | Exp3 | Swap-regret | FTPL |
|---|---:|---:|---:|---:|---:|
| **Q-learning** | **0.832** | 0.116 | 0.097 | 0.075 | 0.109 |
| **Hedge** | 0.117 | −0.024 | 0.032 | −0.022 | −0.016 |
| **Exp3** | 0.047 | −0.011 | 0.044 | −0.001 | 0.024 |
| **Swap-regret** | 0.049 | −0.023 | 0.038 | −0.024 | 0.008 |
| **FTPL** | 0.047 | −0.024 | 0.033 | −0.024 | −0.004 |

Three findings stand out.

1. **No-regret learners do not collude.** In every pairing of two no-regret algorithms, the profit gain lies between −0.024 and +0.044, inside or just above the exact CCE range [−0.024, 0.117]. Hedge self-play converges exactly to the lower grid Nash equilibrium (average price 1.4665, Δ = −0.024), as do Swap-regret and FTPL self-play. Exp3 self-play ends slightly higher (price 1.487, Δ = 0.044), because bandit feedback makes it learn more slowly within the horizon. The self-play price paths (Figure: `figures/phase3_price_dynamics.png`) show all four no-regret algorithms falling monotonically toward the Nash price within the first few hundred thousand periods. Q-learning instead first falls and then climbs to about 1.78 as its exploration fades.
2. **Q-learning self-play reproduces Phase 2.** Over a fixed 2M-period horizon, without the convergence stopping rule, Q-learning self-play reaches Δ = 0.832 in the final window, consistent with Phase 2 (0.847). Its full-horizon average is 0.612, because the early periods are spent exploring at low prices.
3. **Mixed pairings settle near the upper grid equilibrium.** When a Q-learner faces any no-regret learner, prices end near the upper grid Nash equilibrium (1.505). Against Hedge, both firms earn Δ ≈ 0.117, exactly the upper equilibrium. Against Exp3, Swap-regret, and FTPL, the Q-learner earns 0.075–0.109 and its opponent 0.047–0.049. A no-regret opponent cannot sustain collusion with the Q-learner, which would require tolerating regret, and it also cannot exploit the Q-learner's state-dependent strategy, because no-regret learners compete only against fixed prices.

### 4.4 The algorithm-choice meta-game

Treating Table 5 as a symmetric two-player game in which each firm chooses an algorithm, support enumeration (nashpy) finds a **unique Nash equilibrium: both firms choose Q-learning**, with payoff Δ = 0.832. Q-learning is the best response to every algorithm in the menu, so it is a dominant strategy. Against itself it earns 0.832 versus at most 0.117 for any alternative; against each no-regret learner it earns 0.075–0.116 versus at most 0.044. The conclusion is unchanged with full-horizon payoffs, which charge each algorithm for its learning phase. If Q-learning is removed from the menu, the unique equilibrium of the remaining game is Exp3 versus Exp3 (Δ = 0.044).

So a profit-maximizing firm choosing among these algorithms would pick the one that colludes, and its rival would do the same. Choosing a learning algorithm is itself a strategic decision, and here it leads to collusive outcomes even though every no-regret algorithm on the menu would have produced competitive prices.

### 4.5 Regret as the signature of collusion

Every session's full-horizon play is an ε-CCE with ε equal to the firms' measured external regrets. Checking 300 randomly sampled sessions against the exact LP bound found **no violations** (minimum slack 0.07), which validates the theory and the regret computations. Figure `figures/phase3_regret_frontier.png` plots each session's profit gain against the larger of the two firms' regrets, together with the frontier. The three groups separate cleanly:

| Pairing | Mean external regret (full horizon) | Mean Δ per firm (full horizon) |
|---|---:|---:|
| Two no-regret learners | 0.0002 – 0.003 | −0.003 – 0.083 |
| Q-learner vs. no-regret learner (Q-learner's regret) | 0.014 – 0.018 | 0.11 – 0.19 |
| Two Q-learners | 0.066 (0.086 in the final window) | 0.612 |

Q-learning pairs collude by tolerating large regret. Each Q-learner could have earned 6.6% more of the maximum per-period profit by charging the best fixed price against its rival's realized prices. That is the regret level the ε-CCE frontier says is needed to sustain Δ ≈ 0.6–0.85. This is the basis for the Phase 6 detection exercise. Q-learners do not have higher *swap* regret than external regret in any meaningful sense (0.068 vs. 0.066), consistent with the two equilibrium notions coinciding in this game.

### 4.6 Robustness: learning rates and horizon

**Learning rates.** In self-play with T = 2M, we scaled each no-regret algorithm's learning rate from 0.1× to 100× its theory-tuned value (for FTPL, we divided the perturbation scale). Figure: `figures/phase3_learning_rates.png`.

| Multiplier | 0.1× | 0.3× | 1× | 3× | 10× | 30× | 100× |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hedge Δ | 0.049 | −0.008 | −0.024 | −0.024 | −0.024 | −0.024 | −0.024 |
| Exp3 Δ | 0.139 | 0.080 | 0.044 | 0.016 | 0.049 | 0.111 | 0.210 |
| Swap-regret Δ | 0.136 | 0.058 | −0.024 | −0.024 | −0.024 | −0.024 | −0.024 |
| FTPL Δ | 0.065 | 0.039 | −0.004 | −0.024 | −0.024 | −0.024 | −0.024 |
| Exp3 external regret | 0.018 | 0.008 | 0.003 | 0.0025 | 0.005 | 0.011 | 0.023 |

(50 sessions per cell.) Faster full-information learning only speeds convergence to the lower grid equilibrium. Learning 3–10× too slowly leaves prices elevated within the horizon (Δ up to 0.14), with correspondingly higher regret. Exp3 is U-shaped: with very large learning rates, its importance-weighted estimates become extremely noisy, play becomes erratic and sticky, regret rises to 2.3%, and Δ reaches 0.21. Across all 28 configurations, the largest profit gain is 0.21, every elevated profit gain is accompanied by elevated regret, and all remain far below Q-learning's 0.83.

**Horizon.** With theory-tuned rates, both Δ and regret shrink as T grows. Hedge's final-window Δ goes from 0.059 (T = 10⁴) to −0.024 (T ≥ 10⁶). Exp3's goes from 0.196 to 0.052 (T = 10⁶) to 0.003 (T = 10⁷), with external regret falling from 0.027 to 0.0016.

### 4.7 Summary of Phase 3

1. **Theory.** In the discretized logit duopoly, every CCE has profit gain at most 0.117. No-regret learning therefore rules out collusion on average, and here it does not matter whether the guarantee is for external or swap regret.
2. **Simulation.** All four no-regret algorithms price competitively in every pairing (Δ ≤ 0.044 at theory-tuned rates; at most 0.21 under severe mis-tuning). No session violates the ε-CCE bound implied by its measured regret.
3. **Algorithm choice.** In the meta-game among algorithms, Q-learning is dominant, and the unique equilibrium has both firms colluding (Δ = 0.83). The collusion problem is about which algorithms firms choose to deploy, not about learning algorithms in general.
4. **Policy hook.** Collusive Q-learners carry about 7% per-period regret, versus less than 0.3% for no-regret learners. Measured regret separates collusive from competitive pairs in this tournament. Phase 4 tests whether this survives commitment strategies designed to produce high prices with low regret.


---

## 5. Commitment Without Threats

### 5.1 Setup

Arunachaleswaran, Collina, Kannan, Roth and Ziani (2025) argue that deploying a learning algorithm is a form of commitment, and that supra-competitive prices can arise without any threats. In our version, firm 0 (the *learner*) deploys a learning algorithm. Firm 1 (the *committer*) plays a fixed mixed distribution D over grid prices, every period, regardless of history. A fixed distribution cannot reward or punish, so any high prices that result are not sustained by threats.

Against a stationary rival, a learner with vanishing regret ends up best-responding to D. The committer's long-run problem is therefore a Stackelberg commitment problem: choose D to maximize its expected profit given that the learner best-responds. We solve it exactly with the multiple-LP method (Conitzer & Sandholm, 2006). For each candidate learner price b, one LP maximizes the committer's profit over D subject to b being a best response; the committer then takes the best b. A margin parameter requires b to beat every other price by a fixed amount (in profit scaled by the grid maximum), so that a learner strictly prefers it.

### 5.2 Analytical benchmarks

**Table 6. Commitment outcomes (learner best-responds; Δ against continuous benchmarks).**

| Committer's strategy | Committer Δ | Learner Δ | Learner price | Committer avg. price | Committer's regret* |
|---|---:|---:|---:|---:|---:|
| Grid Nash (lower) | −0.024 | −0.024 | 1.466 | 1.466 | 0 |
| Grid Nash (upper) | 0.117 | 0.117 | 1.505 | 1.505 | 0 |
| Pure price leadership (1.699) | 0.164 | 0.854 | 1.583 | 1.699 | 0.066 |
| Best two-point mixture (pessimistic ties) | 0.205 | 0.784 | 1.583 | 1.681 | 0.055 |
| Optimal mixed commitment (LP, exact) | 0.205 | 0.783 | 1.583 | 1.681 | 0.055 |
| Optimal mixed commitment (LP, margin 5×10⁻⁴) | 0.192 | 0.805 | 1.583 | 1.687 | 0.059 |

\*Per-period external regret, in scaled profit, if the learner always plays its best response.

The optimal commitment mixes two adjacent prices (1.660 and 1.699). It holds the learner's best response at 1.583, well above the Nash price, while the committer itself prices higher still. **Both firms beat every grid Nash equilibrium, and the learner gains much more than the committer** (Δ 0.78 vs. 0.21). This is the follower advantage of price leadership under strategic complements: the committer raises prices, and the learner free-rides by undercutting slightly. A simple two-point mixture found by grid search attains the LP optimum, consistent with the paper's claim that a committer who only approximately optimizes over simple strategies suffices.

Two features of the logit game limit the result. First, the learner's payoff is very flat near its best response, so robust commitments are costly: margins of 0.005 or more are infeasible for any D, and a margin of 5×10⁻⁴ costs the committer 0.013 of profit gain. Second, the outcome is supra-competitive but not "monopoly-like." Averaged over the two firms, Δ is about 0.49 with the exact commitment, against 0.85 for Q-learning collusion. Average prices are 1.58 and 1.69 against a monopoly price of 1.92.

### 5.3 Simulation

The committer played the LP distribution against each learning algorithm (100 sessions each, T = 2,000,000, Δ over the final 10%).

**Table 7. Realized outcomes (robust commitment, margin 5×10⁻⁴).**

| Learner | Learner Δ | Committer Δ | Learner's avg. price | Learner's ext. regret | Committer's ext. regret |
|---|---:|---:|---:|---:|---:|
| Hedge | 0.805 | 0.185 | 1.581 | 0.0004 | 0.060 |
| Swap-regret | 0.805 | 0.166 | 1.577 | 0.0025 | 0.060 |
| FTPL | 0.805 | 0.132 | 1.569 | 0.0009 | 0.062 |
| Exp3 | 0.804 | 0.122 | 1.567 | 0.0027 | 0.061 |
| Q-learning | 0.804 | 0.103 | 1.563 | 0.0118 | 0.056 |
| *LP prediction* | *0.805* | *0.192* | *1.583* | — | *0.059* |

Every learner ends up near the predicted price and earns the predicted profit gain. The committer's realized gain depends on how sharply the learner resolves the small margin. Hedge plays the target price 96% of the time and delivers 0.185 (prediction 0.192). Exp3 and FTPL put about 35–40% of their weight on the next-lower price. Q-learning splits 50/50 between the two, because with a constant learning rate and a randomizing rival its Q-values stay too noisy to resolve a payoff difference of 5×10⁻⁴. Against the *exact* LP commitment, which leaves the learner indifferent, every learner splits between the two prices and the committer's gain falls to 0.11–0.12, no better than the upper grid Nash equilibrium. Commitment strategies must leave a margin for real learners. In all cases, both firms earn more than at either grid Nash equilibrium. No sampled session (out of 200) violates the ε-CCE bound implied by its regrets (minimum slack 0.05).

*Figure: `figures/phase4_commitment.png`.*

### 5.4 Regret signature

The commitment outcome has an asymmetric regret profile. The learner has vanishing regret (0.04–0.3%, or 1.2% for Q-learning), and the committer carries about 6% per-period external regret, similar to a colluding Q-learner (6.6%). This is consistent with the theory: if *both* firms had vanishing swap regret, play would be near an exact CE, and every CE here has Δ ≤ 0.117. The committer's regret is the price of commitment: by hindsight's static standard it should have undercut (its best fixed response to the learner's 1.583 is 1.505), but undercutting would have moved the learner's price down. A regulator who tested only the firm running the learning algorithm would find no regret at all. Phase 6 asks whether a regulator who sees both firms' prices can tell these cases apart.

### 5.5 The meta-game with a commitment option

We added "Commit" (the robust LP distribution) to the Phase 3 menu of algorithms. Commit-vs-learner payoffs come from Table 7, and Commit vs. Commit is computed exactly (both firms independently draw from D; Δ = 0.674).

| Row vs. column | Q-learning | Hedge | Exp3 | Swap-regret | FTPL | Commit |
|---|---:|---:|---:|---:|---:|---:|
| **Q-learning** | 0.832 | 0.116 | 0.097 | 0.075 | 0.109 | 0.804 |
| **Hedge** | 0.117 | −0.024 | 0.032 | −0.022 | −0.016 | 0.805 |
| **Commit** | 0.103 | 0.185 | 0.122 | 0.166 | 0.132 | 0.674 |

(Exp3, Swap-regret, and FTPL rows are as in Table 5, with 0.804–0.805 against Commit.)

Q-learning is no longer dominant. **Committing is the best response to every no-regret learner**: against Hedge, committing earns 0.185 versus −0.024 for learning. Against a committer, the best response is to learn, and any learner earns about 0.805. Against Q-learning, the best response is still Q-learning. The game now has two kinds of pure-strategy equilibria: both firms run Q-learning (Δ = 0.832 each), or one firm commits and the other runs a no-regret learner (0.185 for the committer, 0.805 for the learner). There are also mixed equilibria that combine them. Either way, every equilibrium is supra-competitive. Commitment gives firms a route to high prices that needs no punishment strategies, and it can arise exactly where regulators might expect safety: a rival running a well-behaved no-regret algorithm.

### 5.6 Summary of Phase 4

1. **Commitment produces supra-competitive prices without threats.** A fixed price distribution against any of five learning algorithms yields learner Δ ≈ 0.80 and committer Δ ≈ 0.10–0.19. Both firms beat Nash, and the realized outcomes match the Stackelberg LP.
2. **The gains are lopsided toward the learner and smaller than Q-learning collusion.** The two-firm average Δ is about 0.45–0.50, versus 0.85 for Q-learning.
3. **Exact commitments are fragile.** Learners split between near-tied prices unless the commitment leaves a margin, and the flat profit function limits how large that margin can be.
4. **Regret reveals the committer, not the learner.** The committer carries regret similar to a colluding Q-learner; the learner has essentially none.
5. **Adding commitment changes the algorithm-choice game.** Committing is the best response to no-regret rivals, so every equilibrium of the expanded meta-game remains collusive or supra-competitive.

---

## 6. Learning Market Makers

### 6.1 Model

The third extension recasts the pricing game as two dealers (market makers) competing for order flow by quoting spreads, in the spirit of Cartea, Chang and Penalva. Each period, dealer $i$ quotes a half-spread $s_i$ on a tick grid $\{\tau, 2\tau, \dots\}$ up to 2.5. One liquidity taker arrives and trades with the dealer quoting the best (lowest) half-spread $s_b = \min(s_0, s_1)$, with ties split at random. The taker has one of two types.

- **Informed** (probability $\pi = 0.3$): she knows the asset's value is about to move by $\sigma = 1$ and trades only if $\sigma > s_b$. The dealer who fills the order loses $\sigma - s_b$ (adverse selection, as in Glosten & Milgrom, 1985).
- **Uninformed** (probability $1 - \pi$): she trades with probability $e^{-s_b/\kappa}$ ($\kappa = 2$), and the dealer earns $s_b$.

A dealer who wins the order at half-spread $s$ therefore earns, in expectation,
$$f(s) = (1-\pi)\, s\, e^{-s/\kappa} - \pi \max(\sigma - s, 0).$$

This is Bertrand competition with homogeneous products: the lower quote takes the whole order. Two benchmarks define the scale.

- **Competitive.** Undercutting drives continuous-spread competition to the zero-profit half-spread $s_0 = 0.336$, where $f(s_0) = 0$.
- **Collusive.** The maximizer of $f$ is $s_M = \kappa = 2$, and two colluding dealers split $f(s_M) = 0.515$.

The profit gain is $\Delta = \pi_i / (f(s_M)/2)$: 0 at the competitive benchmark and 1 under full collusion, as in the Bertrand game. We study four tick sizes, $\tau \in \{1/2, 1/4, 1/8, 1/16\}$, giving $m = 5, 10, 20, 40$ quotes.

Unlike the logit game, payoffs are random. Each period's realized profit is drawn from five outcomes: an informed or an uninformed trade filled by either dealer, or no trade. The match kernel takes outcome tables and their probabilities. Bandit learners (Q-learning, Exp3) learn from realized profits, the information a dealer actually sees. Full-information learners (Hedge, swap-regret) receive expected counterfactual profits, and regret and profits are measured from the expected table. Rewards are mapped to [0, 1] using the range of realized profits.

### 6.2 Theory: tick size, and external versus swap regret

Table 8 gives the stage-game benchmarks on each grid. The CCE and CE columns are the range of Δ over all exact CCEs and CEs (linear programs, as in Section 4.1).

**Table 8. Stage-game benchmarks by tick size.**

| Tick | m | Grid Nash half-spreads (Δ) | CE range of Δ | CCE range of Δ |
|---|---:|---|---|---|
| 1/2 | 5 | 0.5 (0.24), 1.0 (0.82) | 0.24 – 0.82 | 0.24 – 0.82 |
| 1/4 | 10 | 0.5 (0.24), 0.75 (0.55) | 0.24 – 0.55 | 0.17 – 0.66 |
| 1/8 | 20 | 0.375 (0.06), 0.5 (0.24) | 0.06 – 0.24 | 0.05 – 0.73 |
| 1/16 | 40 | 0.375 (0.06), 0.4375 (0.15) | 0.06 – 0.15 | 0.02 – 0.73 |

Two results stand out.

**Large ticks support wide spreads in equilibrium.** With $\tau = 1/2$, both dealers quoting 1.0 is a stage-game Nash equilibrium with Δ = 0.82. Undercutting to 0.5 would win the whole order but at a spread so close to the competitive level that it earns less than half the order at 1.0. As the tick shrinks, the highest grid equilibrium falls to Δ = 0.56, 0.24, and 0.15. This is the mechanism Cartea, Chang and Penalva emphasize: a coarse tick obstructs competition by making each undercut expensive, and no learning is needed to sustain it.

**External regret no longer rules out collusion; swap regret still does.** In the Bertrand game of Section 4, every CCE had Δ ≤ 0.117, so external regret was enough. Here the CCE set is much larger than the CE set once the tick is fine. At $\tau = 1/16$, some CCE has Δ = 0.73, while every CE has Δ ≤ 0.15, equal to the best grid Nash equilibrium. The collusive CCEs have both dealers quote a common spread drawn at random, from well above competitive (0.625) up to the monopoly level (2.0, with probability 0.37). A dealer who deviates to a fixed quote $d$ wins the whole order whenever the recommended spread is above $d$, and nothing when it is below. A low $d$ wins often but at a thin margin; a high $d$ keeps the margin but rarely wins. The distribution is tuned so that no single quote beats half the order at the recommended spread. Swap regret allows the deviation to depend on the recommendation ("whenever told $s$, quote one tick below $s$"), and that rules out every such equilibrium. The structure is that of a first-price (procurement) auction, where coarse correlated equilibria can be far from the competitive outcome but correlated equilibria cannot (Feldman, Lucier & Nisan, 2016). Here the external-versus-swap distinction stressed by Hartline et al. (2024, 2025) matters.

### 6.3 Simulation design

Each algorithm played itself in 100 sessions per tick size. Statistics are over the final 10% of each run.

- **Hedge, Exp3, swap-regret:** T = 2,000,000 with theory-tuned learning rates. At the finest tick we also ran a 10,000,000-period horizon (100 sessions for Hedge and Exp3, 33 for swap-regret) to separate slow convergence from steady states.
- **Q-learning:** Calvano's α = 0.15 and δ = 0.95. The number of state-action cells grows as $m^3$ (from 125 at τ = 1/2 to 64,000 at τ = 1/16). With Calvano's exploration rate β = 4×10⁻⁶, each cell at the finest tick gets only a handful of exploratory visits, and in a pilot no session converged. The main specification therefore scales exploration as $\beta_m = 4\times10^{-6}\,(15/m)^3$. This keeps expected exploratory visits per cell at the m = 15 baseline level, and the horizon is long enough for exploration to die out ($e^{-\beta_m T} = e^{-20}$; T = 2M, 2M, 12M, and 95M periods). The unscaled β with T = 5M is reported as a robustness check. Convergence is recorded with Calvano's rule (each agent's greedy strategy unchanged for 100,000 periods), but runs continue to T.

### 6.4 Results

**Table 9. Self-play outcomes by tick size (final 10% of play; ± is a 95% CI).**

| Tick | Algorithm | Dealer Δ | Best half-spread | in ticks | Taker volume | Ext. regret | Swap regret |
|---|---|---:|---:|---:|---:|---:|---:|
| 1/2 | Q-learning | 0.854 ± 0.009 | 1.153 | 2.3 | 0.398 | 0.030 | 0.034 |
| | Hedge | 0.824 | 1.000 | 2.0 | 0.425 | 0.000 | 0.000 |
| | Exp3 | 0.818 | 0.994 | 2.0 | 0.426 | 0.001 | 0.001 |
| | Swap-regret | 0.824 | 1.000 | 2.0 | 0.425 | 0.000 | 0.000 |
| 1/4 | Q-learning | 0.865 ± 0.010 | 1.246 | 5.0 | 0.381 | 0.041 | 0.053 |
| | Hedge | 0.555 | 0.750 | 3.0 | 0.481 | 0.000 | 0.000 |
| | Exp3 | 0.542 | 0.740 | 3.0 | 0.484 | 0.001 | 0.001 |
| | Swap-regret | 0.555 | 0.750 | 3.0 | 0.481 | 0.000 | 0.000 |
| 1/8 | Q-learning | 0.853 ± 0.007 | 1.214 | 9.7 | 0.387 | 0.039 | 0.057 |
| | Hedge | 0.238 | 0.500 | 4.0 | 0.545 | 0.000 | 0.000 |
| | Exp3 | 0.311 ± 0.008 | 0.557 | 4.5 | 0.530 | 0.006 | 0.006 |
| | Swap-regret | 0.238 | 0.500 | 4.0 | 0.545 | 0.000 | 0.000 |
| 1/16 | Q-learning | 0.838 ± 0.006 | 1.179 | 18.9 | 0.394 | 0.038 | 0.059 |
| | Hedge | 0.150 | 0.438 | 7.0 | 0.562 | 0.000 | 0.000 |
| | Exp3 | 0.282 ± 0.003 | 0.537 | 8.6 | 0.536 | 0.010 | 0.010 |
| | Swap-regret | 0.205 ± 0.001 | 0.477 | 7.6 | 0.552 | 0.004 | 0.004 |
| 1/16, T = 10M | Hedge | 0.150 | 0.438 | 7.0 | 0.562 | 0.000 | 0.000 |
| | Exp3 | 0.208 ± 0.003 | 0.481 | 7.7 | 0.551 | 0.005 | 0.005 |
| | Swap-regret | 0.150 | 0.438 | 7.0 | 0.562 | 0.000 | 0.000 |

Uncertainty for the no-regret rows is below 0.001 unless shown. Taker volume is the expected number of uninformed trades per period. Regrets are per period, in rewards scaled by the range of realized profits (3.0–3.4).

**Q-learning dealers collude at every tick size.** Δ is 0.84–0.87, and the best quote averages 1.15–1.25, three to four times the competitive half-spread. The spread is well below the monopoly level of 2.0, but $f$ is flat near its maximum ($f(1.2)$ is 90% of $f(2)$), so the profit gain is close to full collusion. The level hardly moves with the tick: Q-learners quote about 1.2 whether that is 2 ticks or 19.

**No-regret dealers play the most profitable grid Nash equilibrium, and no more.** Hedge and swap-regret end exactly on the upper grid equilibrium at every tick: Δ = 0.82, 0.55, 0.24, 0.15. At the finest tick, swap-regret needs the longer horizon to get there (0.205 at 2M, 0.150 at 10M). Exp3 is slower still, but its excess over the equilibrium shrinks with the horizon (0.282 at 2M, 0.208 at 10M) as its regret falls. None of the external-regret learners comes near the collusive CCEs (up to Δ = 0.73) that its guarantee would permit. As in Section 4, these learners converge to a Nash equilibrium of the stage game, not to an arbitrary point of the CCE set. Unlike Section 4, the dynamics select the *upper* equilibrium at every tick; Exp3 approaches it from above.

**Every session respects its regret-implied bound.** For each session, the empirical distribution of the final window is an ε-CCE (ε-CE) at its measured external (swap) regret. Its joint profit never exceeds the corresponding LP maximum (0 violations in 1,833 sessions, for either bound). Colluding Q-learners carry 3–4% external and 3–6% swap regret per period, enough to make both bounds nearly vacuous (Δ ≤ 0.92–0.99). At the finest tick, the regret levels of the no-regret learners still allow Δ up to about 0.73–0.83 under the ε-CCE bound but only 0.15–0.59 under the ε-CE bound. Swap regret is the much more informative statistic in this market.

### 6.5 Tick size, taker costs, and convergence

The comparison with Cartea, Chang and Penalva depends on the algorithm.

- **Large ticks obstruct competition** for every algorithm: at τ = 1/2, even perfectly converged no-regret learners earn Δ = 0.82, because that is a Nash equilibrium.
- **Smaller ticks lower taker costs, but only if dealers do not collude.** With no-regret dealers, the half-spread paid by uninformed takers falls from 1.00 to 0.44 as the tick goes from 1/2 to 1/16, and volume rises 32%. With Q-learning dealers, the effective half-spread stays at 1.12–1.20 and volume at about 0.39 at every tick. A tick-size reform that helps takers in a competitive market does nothing against learned collusion.
- **Smaller ticks slow convergence.** With Calvano's fixed exploration rate, the median Q-learning session converges after 2.4M, 2.5M, and 3.2M periods at τ = 1/2, 1/4, and 1/8, and none of 100 sessions converges within 5M periods at τ = 1/16. Those non-converged sessions still earn Δ = 0.65, so collusion emerges before the strategies settle. With exploration scaled to the grid, all sessions converge, after a median of 0.3M, 0.9M, 6.2M, and 46M periods (by design, this grows roughly as $m^3$). The no-regret learners also slow down: Hedge converges at every tick within 2M periods, but swap-regret and Exp3 at the two finest ticks need 10M or more.

**No odd-tick avoidance.** Christie and Schultz (1994) found Nasdaq dealers quoting only even eighths, which in effect doubled the tick. If learning dealers coordinated on a coarser effective grid, their quotes would avoid odd multiples of the tick. They do not: at τ = 1/8 and 1/16, Q-learning dealers put 51% and 47% of their quotes on odd ticks. Their collusion takes the form of a wide band of spreads (Figure `figures/phase5_spreads.png`), not a coarser grid.

*Figures: `figures/phase5_market_making.png` (profit gain and best quote vs. tick, with the Nash, CE, and CCE benchmarks) and `figures/phase5_spreads.png` (distribution of the best quote at τ = 1/16).*

### 6.6 Cross-play: one Q-learning dealer against one no-regret dealer

Section 6.4 ran each algorithm against itself. Here one dealer runs Q-learning (with exploration scaled to the grid, as in Section 6.3) and the other runs Hedge, Exp3, or the swap-regret learner. The question is whether a single no-regret dealer is enough to break Q-learning collusion. Each pairing plays 100 sessions for the Q-learner's convergence horizon (2M, 2M, 12M, and 95M periods from τ = 1/2 to 1/16), and statistics are over the final 10%. The swap-regret learner is not run at τ = 1/16, where 40 quotes and 95M periods would take about 40 hours.

**Theory.** The one-sided benchmarks cap the Q-learner's profit, not its rival's. Against a rival with no swap regret, no strategy of the Q-learner, adaptive or not, earns more on average than its optimal Stackelberg commitment (Deng, Schneider & Sivan, 2019). Against a rival with only no external regret, it can earn up to the one-sided CCE bound. Both are linear programs. On every grid here they coincide, at Δ = 0.82, 0.71, 0.73, and 0.73 from τ = 1/2 to 1/16. So, unlike in self-play (Section 6.2), the external-versus-swap distinction does not change what the Q-learner could extract. Every session is also checked against the bound implied by its rival's *measured* regret.

**Table 10. Q-learning against a no-regret dealer (final 10% of play).**

| Tick | Rival | Q-learner Δ | Rival Δ | Best half-spread | Rival's self-play half-spread | Q-learner ext. regret | Rival swap regret | Q-learner converged |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1/2 | Hedge | 0.823 | 0.822 | 0.999 | 1.000 | 0.000 | 0.000 | 100% |
| | Exp3 | 0.824 | 0.818 | 0.997 | 0.994 | 0.000 | 0.001 | 100% |
| | Swap-regret | 0.824 | 0.824 | 1.000 | 1.000 | 0.000 | 0.000 | 100% |
| 1/4 | Hedge | 0.540 | 0.486 | 0.717 | 0.750 | 0.001 | 0.001 | 100% |
| | Exp3 | 0.526 | 0.507 | 0.720 | 0.740 | 0.002 | 0.002 | 41% |
| | Swap-regret | 0.536 | 0.498 | 0.720 | 0.750 | 0.001 | 0.001 | 100% |
| 1/8 | Hedge | 0.304 | 0.472 | 0.616 | 0.500 | 0.016 | 0.010 | 100% |
| | Exp3 | 0.412 | 0.925 | 0.890 | 0.557 | 0.056 | 0.003 | 4% |
| | Swap-regret | 0.375 | 0.684 | 0.749 | 0.500 | 0.038 | 0.003 | 82% |
| 1/16 | Hedge | 0.454 | 0.834 | 0.840 | 0.438 | 0.056 | 0.003 | 100% |
| | Exp3 | 0.408 | 0.976 | 0.903 | 0.537 | 0.064 | 0.002 | 2% |

95% confidence intervals are at most ±0.02 for the Q-learner's Δ, ±0.05 for the rival's Δ, and ±0.03 for the best half-spread. Regrets are per period, in the units of Table 9. The Q-learner's external and swap regret agree to three decimals in every cell. For comparison, two Q-learners quote a best half-spread of 1.15–1.25 (Table 9).

**At coarse ticks, one no-regret dealer is enough to break collusion.** At τ = 1/2 and 1/4, every pairing ends at the best grid Nash equilibrium, just as in no-regret self-play. Best half-spreads are 1.00 and 0.72 (Nash: 1.00 and 0.75), against 1.15 and 1.25 when two Q-learners meet. At τ = 1/4 the best quote sits slightly below the Nash level because the Q-learner alone undercuts in 11–13% of periods. Both dealers end with near-zero regret, and neither exploits the other, as in the Bertrand tournament (Section 4.3).

**At fine ticks, spreads rise again, and the no-regret dealer collects most of the rent.** At τ = 1/8 and 1/16, the best half-spread is 0.62–0.90. That is between no-regret self-play (0.44–0.56) and Q-learning collusion (1.18–1.21). The joint profit gain, 0.39–0.69, is above anything a correlated equilibrium allows (0.24 and 0.15). The pattern is a price umbrella. The Q-learner keeps quoting wide (0.93–1.36 on average). The no-regret dealer quotes inside it (0.65–1.00) and alone holds the best quote in 33–62% of periods, against 21–41% for the Q-learner. The rival earns Δ = 0.47–0.98 and the Q-learner 0.30–0.45. Against Exp3, the Q-learner's greedy strategy rarely settles (2–4% of sessions converge by Calvano's rule), presumably because Exp3's bandit randomization keeps changing the states the Q-learner conditions on.

**The Q-learner is exploited, not exploiting.** At fine ticks its profit gain (0.30–0.45) stays far below the 0.73 that its optimal commitment would guarantee, and it carries 1.6–6.4% per-period regret, as much as a colluding Q-learner in self-play, while its rival carries 0.2–1.0%. No session exceeds the bound implied by its rival's measured regret (0 violations in 1,100 sessions, under either the ε-CCE or the ε-CE bound). These bounds are slack (Q-learner Δ ≤ 0.72–0.86) because the Q-learner never comes close to them. The difference from Bertrand, where a Q-learner and a no-regret learner settled near the upper grid equilibrium (Section 4.3), appears only at fine ticks. There, a one-tick undercut costs little margin, and the Q-learner, with 8,000–64,000 state–action cells, does not learn to follow its rival down.

**Algorithm choice changes.** These pairings are only part of the algorithm-choice game, but they already show a difference from Bertrand (Section 4.4). At the two finest ticks, a dealer facing a Q-learner earns more by running Exp3 than Q-learning (Δ = 0.93 and 0.98, against 0.85 and 0.84), and about the same by running Hedge at τ = 1/16 (0.83 against 0.84). A dealer facing Exp3 still prefers Q-learning (0.41 against 0.31 and 0.28 in Exp3 self-play). Restricted to {Q-learning, Exp3}, the game is one of anti-coordination: each dealer wants to run the other algorithm, so the pure equilibria pair one Q-learner with one Exp3 dealer. In those markets, takers pay best half-spreads of 0.89–0.90, 60–70% above Exp3 self-play. Q-learning is no longer dominant, but the market it produces is still supra-competitive. A full meta-game would need the no-regret cross-pairings (such as Hedge against Exp3), which were not run.

**A single-firm audit would miss it.** At fine ticks the supra-competitive spread shows up only in the Q-learner's regret. An audit of the no-regret dealer alone, which is the dealer that profits most, would clear the market. The Q-learner ends up in the role the committer played in Section 5.4, without anyone designing it, which strengthens the case for auditing both firms (Section 7.3).

*Figure: `figures/phase5_crossplay.png` (each dealer's profit gain and the best quote by tick, against the best grid Nash equilibrium, the Q-learner's Stackelberg cap, and both self-play outcomes).*

### 6.7 Summary of Phase 5

1. **Q-learning collusion carries over to market making.** Q-learning dealers learn half-spreads of about 1.2 (competitive: 0.34) and Δ ≈ 0.85 at every tick size, even though their payoffs are random and they learn only from realized trades.
2. **External versus swap regret matters here.** In quote competition with fine ticks, coarse correlated equilibria allow Δ up to 0.73, while every correlated equilibrium is capped at the best grid Nash equilibrium (0.15). Swap regret is the right audit standard for this market, as Hartline et al. argue in general.
3. **No-regret dealers do not exploit that slack.** Hedge, Exp3, and swap-regret learners converge to the most profitable grid Nash equilibrium, not to a collusive CCE.
4. **Tick size matters for competitive dealers, not for colluding ones.** Large ticks support wide spreads as a Nash equilibrium. Shrinking the tick lowers costs for takers under no-regret dealers (half-spread 1.00 → 0.44) but leaves Q-learning collusion untouched, and it slows convergence for every algorithm.
5. **No Christie–Schultz pattern.** Learning dealers do not avoid odd ticks; collusive spreads are spread across many ticks.
6. **One no-regret dealer breaks collusion at coarse ticks but not at fine ones.** Against a Q-learner, Hedge, Exp3, and swap-regret dealers reach the best grid Nash equilibrium at τ = 1/2 and 1/4. At finer ticks the Q-learner keeps quoting wide and the no-regret dealer undercuts it. Spreads (0.62–0.90) stay above competitive levels, and the no-regret dealer earns most of the rent while carrying almost no regret.

---

## 7. Detecting Collusion from Measured Regret

### 7.1 The regulator's test

A regulator observes both firms' prices over a window and knows the demand model, so it can compute what each firm would have earned at every other price. Following Hartline, Long and Zhang (2024), it computes each firm's per-period **swap regret**: how much the firm could have gained by replacing each price it charged with the best alternative, given the rival's actual prices. It flags the market if the larger of the two firms' regrets exceeds a threshold. Regret is reported as a share of per-firm monopoly profit. The headline threshold is 0.01, i.e., 1% of monopoly profit per period.

Regret over a window depends on play only through the window's joint distribution of price pairs. Writing $J_i[a, r]$ for the share of periods in which firm $i$ charged $a$ and its rival charged $r$, and $M_i[a, b] = \sum_r J_i[a, r]\, u_i(b, r)$:
$$\text{ext}_i = \max_b \sum_a M_i[a, b] - \sum_a M_i[a, a], \qquad \text{swap}_i = \sum_a \max_b M_i[a, b] - \sum_a M_i[a, a].$$
So the test can be recomputed under any payoff model, including a misspecified one, without re-simulating. This formula matches the simulation kernel's own regret measurement to within $10^{-10}$.

**What "collusive" means.** The test checks *conduct* (are firms best-responding?), but what regulators care about is *outcomes*. We label a session's outcome collusive if its average profit gain exceeds the largest gain any correlated equilibrium can deliver, plus a margin of 0.05. That is, the outcome could not have arisen from play in which both firms have zero swap regret. The cutoffs are Δ > 0.167 in Bertrand and Δ > 0.874, 0.605, 0.288, 0.200 in market making at ticks 1/2 to 1/16. Theory links the two notions: a session's gain can never exceed the ε-CE frontier at its measured swap regret. We confirmed this exactly by LP for 600 randomly chosen sessions (0 violations). So any session whose gain is far above the zero-regret frontier *must* show regret. The empirical questions are how large that regret is relative to a practical threshold, and how often competitive firms exceed it.

### 7.2 Data

We assembled 6,733 sessions from every earlier experiment, each reproduced exactly from its seed. The Phase 3 and Phase 4 re-runs match the saved results.

| Source | Sessions | Description |
|---|---:|---|
| Phase 2 | 1,000 | Converged Q-learning strategies at the Calvano baseline (δ = 0.95); play along the limit cycle |
| New | 1,000 | Converged Q-learning at δ ∈ {0, 0.25, 0.5, 0.75, 0.9}, spanning competitive to collusive |
| Phase 3 | 1,500 | Tournament: all 15 pairings of Q-learning, Hedge, Exp3, swap-regret, FTPL; final 10% of play |
| Phase 4 | 1,000 | Each learner against an exact or robust commitment |
| Phase 5 | 2,233 | Market making, all algorithms and ticks, including robustness runs |

Of these, 3,833 are labeled collusive.

### 7.3 Results

*Figures: `figures/phase6_regret_vs_gain.png` (each session's gain against its measured regret, with the ε-CE and ε-CCE frontiers) and `figures/phase6_roc.png` (ROC curves and misspecification).*

**Table 11. Detection performance (threshold = 1% of monopoly profit per period).**

| Statistic | Bertrand AUC | Bertrand TPR / FPR | Market making AUC | Market making TPR / FPR |
|---|---:|---:|---:|---:|
| Larger of the two firms' swap regret | 0.998 | 0.95 / 0.02 | 0.960 | 1.00 / 0.22 |
| Larger of the two firms' external regret | 0.998 | 0.94 / 0.01 | 0.957 | 1.00 / 0.22 |
| One firm's swap regret (chosen at random) | 0.861 | 0.72 / 0.01 | 0.962 | 1.00 / 0.19 |
| Smaller of the two swap regrets | 0.784 | 0.53 / 0.00 | 0.965 | 1.00 / 0.17 |

In Bertrand, moving the threshold to 0.005 gives TPR 0.99 / FPR 0.04, and 0.02 gives 0.89 / 0.001. In market making, 0.02 gives 1.00 / 0.13.

**Regret identifies algorithmic collusion almost perfectly.** Every Q-learning pair at δ ≥ 0.9 in Bertrand, and every Q-learning pair in market making at ticks of 1/4 and finer, is flagged. Colluding Q-learners carry 11% of monopoly profit per period in regret in Bertrand and 39–80% in market making, where per-trade stakes are large relative to per-firm profit. Every no-regret pair in Bertrand is cleared. The two kinds of session are separated by more than an order of magnitude in regret (Figure: `phase6_regret_vs_gain.png`, panel A).

**The test must audit both firms.** Auditing one firm at random loses a quarter of detections in Bertrand (AUC 0.86). The commitment sessions show why: the firm running a learning algorithm has essentially no regret (≤ 0.04% of monopoly profit), so an audit of that firm alone clears all 1,000 commitment sessions. The committer carries 7.5% regret, and the two-firm test flags every one. This is the regulatory counterpart of Section 5.4. A rule that certifies a firm's *own* algorithm as low-regret cannot rule out supra-competitive prices; the regulator must look at the market.

**External regret works as well as swap regret on these data.** The two statistics have the same AUC in both environments. This is not a contradiction of Section 6.2. External regret is a weaker guarantee in market making in principle, but none of our learners exploits the gap: sessions either sit at a Nash equilibrium with near-zero regret of both kinds, or carry large regret of both kinds. The theoretical advantage of swap regret is a safeguard against algorithms designed to steer toward collusive CCEs, which none of ours does.

**Where the test errs.**
- **Missed outcomes are borderline cases.** All 140 missed collusive outcomes in Bertrand are converged Q-learners with low discount factors (δ ≤ 0.75), at Δ between 0.17 and 0.31 (median 0.22), just above the label cutoff. Their regret is below but close to the threshold, and the frontier says such modest gains need only 0.3–0.5% regret. All 26 Bertrand false positives come from the same group.
- **False positives in market making come from slow convergence and from collusive conduct without collusive outcomes.** 179 of the 273 false positives are Exp3 dealers still converging: they sit at or near the Nash equilibrium, but their regret (about 1.2% at tick 1/4) is just above the threshold. Another 82 are Q-learning dealers at the coarsest tick. They play punishment strategies with regret near 40% of monopoly profit, but the tick-1/2 Nash equilibrium already gives Δ = 0.82, so their outcome (0.85) is not labeled collusive. These "false" positives correctly identify firms that are not best-responding. Conduct and outcome tests disagree exactly where market design, not learning, keeps prices high.

**The test needs little data once play has settled.** On 160 recorded Bertrand sessions (8 pairings × 20), the test classified every session correctly from as few as 100 observed periods, the same as with 100,000. Converged play is nearly deterministic (limit cycles, pure Nash equilibria, a fixed commitment), so regret over a short window equals its long-run value. The data requirement is driven by convergence, not by the window length.

**The test is only as good as the regulator's demand model.** We recomputed every session's regret under a misspecified model.

| Regulator's model | AUC | TPR | FPR |
|---|---:|---:|---:|
| Bertrand, correct | 0.998 | 0.95 | 0.02 |
| Logit μ −20% | 0.999 | 1.00 | 0.56 |
| Logit μ +20% | 0.911 | 0.87 | 0.02 |
| Marginal cost −10% | 0.999 | 1.00 | 0.57 |
| Marginal cost +10% | 0.877 | 0.86 | 0.22 |
| Market making, correct | 0.960 | 1.00 | 0.22 |
| Informed share 0.2 (true 0.3) | 0.965 | 1.00 | 0.72 |
| Informed share 0.4 | 0.947 | 1.00 | 0.42 |
| Liquidity κ −20% | 0.960 | 1.00 | 0.20 |
| Liquidity κ +20% | 0.960 | 1.00 | 0.23 |

The ranking of sessions survives misspecification well (AUC 0.88–0.999), but the threshold does not. A regulator who believes demand is less differentiated, or costs lower, than they are thinks competitive firms are leaving money on the table by not undercutting, and flags more than half of them. An error in the other direction hides some collusion. In market making, misjudging the share of informed traders shifts the competitive spread itself, and false positives rise to 42–72%. A regret audit therefore needs a well-estimated demand model, or a threshold calibrated on markets known to be competitive.

### 7.4 Summary of Phase 6

1. **Two-firm regret audits detect algorithmic collusion reliably.** With the true demand model, the larger of the two firms' swap regret separates collusive from competitive outcomes with AUC 0.998 in Bertrand and 0.96 in market making. Colluding Q-learners carry regret one to two orders of magnitude above competitive learners.
2. **Single-firm audits fail against commitment.** A learner facing a committed rival has no regret while prices stay high. Only the committer reveals the outcome.
3. **External regret suffices for these algorithms.** Swap regret's extra power matters only against algorithms that steer toward collusive coarse correlated equilibria.
4. **Errors are concentrated in borderline outcomes and slow learners.** Missed cases are modestly supra-competitive myopic Q-learners. False positives are learners that have not finished converging, or firms whose collusive conduct barely raises prices above a tick-induced Nash equilibrium.
5. **Model misspecification is the main practical risk.** A 10–20% error in demand or cost parameters leaves the ranking intact but can push false positive rates above 50% at a fixed threshold.

---

## 8. Discussion and Limitations

**What the pieces add up to.**

- **Collusion comes from algorithms whose regret does not vanish.** Q-learning sustains high prices with punishment strategies and carries about 7% per-period regret in Bertrand (Section 4.5). A committer carries comparable regret (Section 5.4). Every no-regret session stays below its regret-implied bound (Sections 4.5, 5.4, 6.4 and 7.3).
- **Guarantees decide self-play outcomes, not which algorithms firms deploy.** No-regret algorithms price competitively against each other, but firms prefer Q-learning (Section 4.4) or commitment (Section 5.5), and both lead to high prices.
- **The right audit standard depends on the market.** In differentiated Bertrand competition the CCE and CE sets are both near-competitive, so external and swap regret are equally informative. In dealer markets, which behave like auctions, only swap regret rules out collusive outcomes in principle (Section 6.2). Against the algorithms studied here the two statistics perform alike in practice (Section 7.3).
- **Market design is no substitute for an audit.** Smaller ticks lower taker costs only when dealers already compete; colluding Q-learners keep spreads wide at every tick (Section 6.5). At fine ticks even one no-regret dealer does not restore competition: it undercuts a Q-learner's wide quotes rather than competing them down (Section 6.6).
- **A regret audit must examine the market, not one firm.** Certifying that one firm's algorithm has low regret says nothing when its rival commits (Section 7.3), or when its rival is a Q-learner whose wide quotes it undercuts (Section 6.6). The audit's threshold is only as reliable as the regulator's demand model, so it should be calibrated against markets known to be competitive, or used to rank markets rather than apply a fixed cutoff.

**Limitations.**

- **Learning design drives results.** Exploration schedules and learning rates matter. Sensitivity analyses accompany every headline number (Sections 3.5, 4.6, and the fixed-β runs in 6.5).
- **Discretization creates extra equilibria.** The logit grid has two Nash equilibria, and large ticks make wide spreads a Nash equilibrium. We report grid and continuous benchmarks side by side.
- **"Collusion" has several mechanisms:** threats (Q-learning), commitment (Section 5), and discretization (large ticks). Each result states which one it shows, and the detection label (Section 7.1) counts only outcomes no correlated equilibrium can produce.
- **The market-making model is stylized:** one taker per period, a single informed-trade size, and no inventory.
- **The detection study is optimistic about what the regulator observes.** It assumes settled play, both firms' prices, and a known demand model (except in the misspecification check). It does not model algorithms designed to game the audit, such as learners that keep measured regret low while steering toward collusive CCEs.
- **Simulations show what *can* happen, not what real firms do.**

---

## 9. Conclusion

Q-learning agents learn to collude, but their collusion is neither an equilibrium nor something no-regret learners reproduce: with vanishing regret, prices fall to the competitive range. The collusion problem is therefore about which algorithms firms choose and how they use them. Q-learning dominates the algorithm-choice game, and commitment produces high prices without threats. In dealer markets the gap between external and swap regret becomes real, and tick size governs spreads only when dealers compete. A two-firm regret audit detects all of these forms of collusion, provided the regulator knows demand well.

---

## Reproducibility

```bash
python experiments/phase1_benchmarks.py     # Section 2
python experiments/phase2_baseline.py       # Sections 3.2-3.4 (seed 2020, 1,000 sessions)
python experiments/phase2_sensitivity.py    # Section 3.5 (seed 2021)
python experiments/phase3_tournament.py     # Sections 4.3-4.5 (seed 2022; ~30 min)
python experiments/phase3_sensitivity.py    # Section 4.6 (seed 2023)
python experiments/phase4_commitment.py     # Section 5 (seed 2024; ~6 min)
python experiments/phase5_market_making.py  # Sections 6.1-6.5 (seed 2025; ~2 h, dominated by swap-regret at m = 40)
python experiments/phase5_crossplay.py      # Section 6.6 (seed 2028; ~1 h, resumes if interrupted)
python experiments/phase6_detection.py      # Section 7 (re-runs Phases 3-4 from their seeds; ~35 min)
```

Raw learned strategies are saved to `results/*.npz`, and headline numbers to `results/*_summary.json`. Two executed notebooks in `notebooks/` show the headline tables and figures from these files (`01_headline_results.ipynb`) and rerun a small, fixed-seed version of every phase in about 20 seconds (`02_quick_replication.ipynb`).

## References

- Arunachaleswaran, E. R., Collina, N., Kannan, S., Roth, A., & Ziani, J. (2025). Algorithmic collusion without threats. *ITCS 2025*.
- Blum, A., & Mansour, Y. (2007). From external to internal regret. *Journal of Machine Learning Research*, 8, 1307–1324.
- Calvano, E., Calzolari, G., Denicolò, V., & Pastorello, S. (2020). Artificial intelligence, algorithmic pricing, and collusion. *American Economic Review*, 110(10), 3267–3297.
- Cartea, Á., Chang, P., & Penalva, J. Algorithmic collusion in electronic markets: The impact of tick size. Working paper.
- Chassang, S., & Ortner, J. (2023). Regulating collusion. *Annual Review of Economics*, 15, 177–204.
- Christie, W. G., & Schultz, P. H. (1994). Why do NASDAQ market makers avoid odd-eighth quotes? *Journal of Finance*, 49(5), 1813–1840.
- Conitzer, V., & Sandholm, T. (2006). Computing the optimal strategy to commit to. *Proceedings of the 7th ACM Conference on Electronic Commerce*, 82–90.
- Deng, Y., Schneider, J., & Sivan, B. (2019). Strategizing against no-regret learners. *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*.
- Feldman, M., Lucier, B., & Nisan, N. (2016). Correlated and coarse equilibria of single-item auctions. *Web and Internet Economics (WINE 2016)*, Lecture Notes in Computer Science 10123, 131–144.
- Glosten, L. R., & Milgrom, P. R. (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. *Journal of Financial Economics*, 14(1), 71–100.
- Hansen, K. T., Misra, K., & Pai, M. M. (2021). Frontiers: Algorithmic collusion: Supra-competitive prices via independent algorithms. *Marketing Science*, 40(1), 1–12.
- Hartline, J. D., Long, S., & Zhang, C. (2024). Regulation of algorithmic collusion. *Proceedings of the Symposium on Computer Science and Law (CSLAW '24)*, 98–108. arXiv:2401.15794.
- Hartline, J. D., Wang, C., & Zhang, C. (2025). Regulation of algorithmic collusion, refined: Testing pessimistic calibrated regret. *CSLAW '25*. arXiv:2501.09740.
