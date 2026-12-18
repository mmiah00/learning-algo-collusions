# Do Learning Algorithms Collude? Q-Learning, No-Regret Learning, and Algorithmic Market Making

*Working draft. Sections are added as each phase of the project is completed. Every number below can be regenerated with the scripts in `experiments/` (see the Reproducibility section).*

---

## Abstract

*(To be finalized when all phases are complete.)* We replicate the central result of Calvano, Calzolari, Denicolò and Pastorello (2020): two independent Q-learning agents that set prices in a repeated logit-demand duopoly learn supra-competitive prices, which they sustain with punishments that resemble reward-and-punishment strategies. Over 1,000 sessions at the paper's baseline parameters, the average profit gain is Δ = 0.847 (paper: 0.849). We also reproduce the paper's limit-cycle frequencies, deviation-unprofitability rates, impulse responses, and equilibrium-check statistics. We then show that the paper's equilibrium test is a one-shot deviation check, and that it overstates how close the learned strategies are to equilibrium. Under an exact best-response test, only 0.2% of sessions are Nash equilibria of the repeated game (the paper reports about 50% under its test). A rival that knew the learned strategies could raise its discounted profit by 16% on average by best-responding. The collusive outcome is robust, but the learned strategies are much more exploitable than the original paper suggests.

---

## 1. Introduction

*(Draft to come.)* Motivation: pricing is increasingly delegated to self-learning algorithms; antitrust law targets agreements and communication, not outcomes; Calvano et al. (2020) showed that Q-learning agents can learn collusive strategies on their own. This project asks (i) whether the result replicates; (ii) whether the type of learning guarantee (external regret vs. swap regret) determines whether collusion emerges; (iii) whether commitment alone, without threats, produces high prices; (iv) whether the phenomenon carries over to market makers competing on spreads; and (v) whether a regulator could detect collusion from prices alone using measured regret.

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

## Reproducibility

```bash
python experiments/phase1_benchmarks.py     # Section 2
python experiments/phase2_baseline.py       # Sections 3.2-3.4 (seed 2020, 1,000 sessions)
python experiments/phase2_sensitivity.py    # Section 3.5 (seed 2021)
```

Raw learned strategies are saved to `results/*.npz`, and headline numbers to `results/*_summary.json`.

## References

- Calvano, E., Calzolari, G., Denicolò, V., & Pastorello, S. (2020). Artificial intelligence, algorithmic pricing, and collusion. *American Economic Review*, 110(10), 3267–3297.
- Arunachaleswaran, E. R., Collina, N., Kannan, S., Roth, A., & Ziani, J. (2025). Algorithmic collusion without threats. *ITCS 2025*.
