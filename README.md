# Do Learning Algorithms Collude?

**Q-learning, no-regret learning, and algorithmic market making in repeated pricing games**

> **Last updated:** December 18, 2026
> **Status:** Phases 1–5 complete (benchmarks, Calvano replication, no-regret tournament, commitment, market making). Next: Phase 6, collusion detection. See [Next steps](#6-next-steps).
> **Full write-up:** [paper/findings.md](paper/findings.md), a research-paper-style draft with every table, robustness check, and caveat.

---

## Abstract

When competing firms hand pricing to self-learning algorithms, can those algorithms learn to keep prices above competitive levels without communicating? We replicate Calvano et al. (AER, 2020): two Q-learning agents in a repeated logit duopoly reach a profit gain of Δ = 0.847 (paper: 0.849) and punish deviations. We also find that their strategies are not equilibria: an informed rival could raise its profit by 16%.

Swapping in no-regret learners (Hedge, Exp3, swap-regret, FTPL) eliminates collusion. Theory predicts this: every coarse correlated equilibrium of the game is near-competitive. Yet when firms choose their algorithm, Q-learning is a dominant strategy. A firm that *commits* to a fixed price distribution produces supra-competitive prices against any no-regret learner, with no threats at all.

Finally, we recast the game as two market makers quoting spreads. Q-learning dealers again collude (Δ ≈ 0.85) at every tick size. Here external regret no longer rules out collusion, but swap regret still does. No-regret dealers settle on the most profitable Nash equilibrium, whose spread shrinks with the tick.

---

## 1. Motivation

Pricing on platforms, in retail, and in financial markets is increasingly set by algorithms that learn from data. Antitrust law targets *agreements* and *communication*, not outcomes. If algorithms can learn to sustain high prices on their own, the existing legal framework may not reach them. Regulators in the US and EU are actively asking whether, and how, to audit pricing algorithms.

The academic literature since Calvano et al. has turned this into a question about **learning guarantees**:

- **Swap regret as an audit test.** Hartline, Long & Zhang (2024) propose auditing a seller's *calibrated* (swap) regret. A seller whose prices are close to best responses to the market conditions it faces passes; one sustaining supra-competitive prices cannot. Hartline, Wang & Zhang (2025) argue that external regret alone is too weak a standard. Chassang & Ortner (2023) review the wider regulatory process (detection, burden of proof, "safe" screening tests), including AI-driven collusion.
- **One-sided guarantees are not enough.** Arunachaleswaran, Collina, Kannan, Roth & Ziani (ITCS 2025) show that when one firm deploys a no-regret algorithm and its rival optimizes against it, high prices can arise without threats. Deploying an algorithm is a form of commitment.
- **Market makers and tick size.** Cartea, Chang & Penalva find that learning market makers can extract rents and that tick size matters. Dou, Goldstein & Ji (NBER, 2025) find similar results for reinforcement-learning speculators. Christie & Schultz (1994) documented Nasdaq dealers avoiding odd-eighth quotes, which kept spreads wide.

This project connects these threads to course theory (correlated equilibria, no-regret learning, Stackelberg commitment) in one reproducible simulation study.

---

## 2. Objective, research questions, and pivots

**Main objective.** Determine *when* learning algorithms produce supra-competitive prices and *which* properties of the algorithm (regret guarantee, commitment, information) decide it. Then test whether a regulator could tell from data.

### Research questions and answers so far

| # | Question | Answer so far |
|---|---|---|
| 1 | **Replication.** Do Q-learning agents reach supra-competitive prices with reward-and-punishment behavior? | **Yes**: Δ = 0.85 with punishments, matching the paper. But the learned strategies are exploitable, not equilibria. |
| 2 | **Regret type.** Does the kind of regret guarantee (external vs. swap) decide whether collusion emerges? | **In logit Bertrand, no.** Every CCE is near-competitive, so any vanishing-regret learner prices competitively. **In market making, yes**: external regret permits collusive outcomes (in theory), swap regret does not. |
| 3 | **Commitment.** Can commitment against a no-regret learner produce high prices without threats? | **Yes.** A fixed price distribution against any no-regret learner makes both firms beat Nash (learner Δ ≈ 0.80, committer 0.10–0.19). |
| 4 | **Market making.** Do learning market makers sustain wide spreads, and how does tick size matter? | **Q-learners collude at every tick.** No-regret dealers play the best grid Nash equilibrium. Large ticks keep spreads wide, and small ticks help takers only when dealers don't collude. |
| 5 | **Detection.** Can a regulator who sees only prices separate collusive from competitive pairs using measured regret? | *Phase 6 (next).* |

### Pivots made during the project

1. **Equilibrium test (Phase 2).** We set out to replicate the paper's equilibrium check and found it is a *one-shot* deviation test. We added an exact best-response solver (policy iteration on the 225-state MDP). The result became a new finding: only 0.2% of sessions are true equilibria.
2. **Regret question reframed (Phase 3).** The plan asked whether external vs. swap regret decides collusion. The LP showed every CCE of the logit game is near-competitive, so the distinction is moot there. We reframed it as *vanishing vs. non-vanishing* regret and carried the external-vs-swap question to the market-making game, where it turns out to matter.
3. **From "do they collude?" to "which algorithm would firms choose?" (Phase 3).** We added FTPL and an algorithm-choice meta-game. That revealed Q-learning as a dominant strategy even though no-regret learners don't collude.
4. **Commitment modeled as a fixed distribution (Phase 4).** Instead of modeling the optimizer's full dynamic response to a learner, we restricted the optimizer to a fixed price distribution, which cannot threaten by construction. We solved its best commitment exactly with a Stackelberg LP. Learners split between tied prices at exact indifference, so we added a robustness margin.
5. **Market-making design (Phase 5).** Random payoffs (informed vs. uninformed takers) required generalizing the simulation kernel to outcome tables. Q-learning's exploration rate had to be scaled with the grid size (∝ m⁻³), because with Calvano's fixed rate no session converged at the finest tick.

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

### 3.4 Experiments

| Phase | Experiment | Scale |
|---|---|---|
| 1 | Continuous and grid benchmarks; grid-size sensitivity | analytic |
| 2 | Calvano replication: profit gains, cycles, impulse responses, equilibrium checks; α × β and δ sensitivity | 1,000 sessions + 10,000 (α × β grid) + 6,500 (δ sweep) |
| 3 | Tournament: 5 algorithms × 5, 2M periods; meta-game; learning-rate and horizon robustness | 1,500 sessions + robustness sweeps |
| 4 | Commitment LPs; Commit vs. each learner; meta-game with Commit | 1,000 sessions |
| 5 | Market making: 4 algorithms × 4 tick sizes (self-play), Q-learning exploration robustness, 10M-period horizon check | 2,233 sessions, up to 95M periods each |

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

![Impulse response to a forced one-period price cut](figures/phase2_impulse_response.png)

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

![Algorithm tournament: profit gain of each algorithm against each rival](figures/phase3_tournament.png)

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

---

## 5. Discussion and limitations

**What the pieces add up to.**
- **Collusion comes from algorithms whose regret doesn't vanish.** Q-learning sustains high prices with punishment strategies, and those show up as about 3–7% per-period regret.
- **Guarantees don't decide which algorithm firms deploy.** No-regret algorithms are competitive in self-play, but they don't win the algorithm-choice game: firms prefer Q-learning or commitment, both of which lead to high prices.
- **The right audit statistic depends on the market.** In logit Bertrand, external and swap regret are equally informative. In dealer markets, which behave like auctions, only swap regret rules out collusive outcomes.
- **Market design is no substitute for an audit.** Tick-size reform lowers costs only when dealers are already competitive.

**Limitations.**
- **Learning design drives results.** Exploration and learning rates matter, so sensitivity analyses are reported with every headline number.
- **Discretization** creates extra equilibria. Grid and continuous benchmarks are reported side by side.
- **"Collusion" has several mechanisms:** threats (Q-learning), commitment (Phase 4), or discretization (large ticks). Each result states which one it shows.
- **Simulations show what *can* happen, not what real firms do.** The market-making model is stylized (one taker per period, a single informed-trade size).

---

## 6. Next steps

*As of December 18, 2026:*

- [x] **Phase 1, benchmarks:** logit demand, Nash/monopoly prices (continuous and grid), profit-gain metric
- [x] **Phase 2, Calvano replication:** profit gains, impulse responses, sensitivity, exact equilibrium checks
- [x] **Phase 3, no-regret tournament:** Hedge, Exp3, swap-regret, FTPL; CCE/CE bounds; meta-game
- [x] **Phase 4, commitment:** Stackelberg commitment against learners; meta-game with commitment
- [x] **Phase 5, market making:** spreads, tick size, taker costs, convergence, odd-tick clustering
- [ ] **Phase 6, detection (next):** a regulator's test using each firm's empirical external and swap regret computed from observed prices.
  - Label sessions from Phases 3–5 as collusive or competitive and measure separation with ROC curves.
  - Document failure cases: the commitment experiments, where the learning firm has near-zero regret while prices stay high, and market making, where the external-regret bound is loose.
- [ ] **Phase 7, write-up:** finish the paper's introduction and discussion, trim it to 8–12 pages, and add reproducible notebooks.
- **Possible extensions:**
  - Cross-play between Q-learning and no-regret dealers in the market-making game.
  - Punishment and impulse-response analysis for colluding dealers.
  - A faster swap-regret kernel; the 40-quote grid dominates Phase 5 runtime.

---

## 7. Tech stack and how it is built

**Stack:**
- **Python 3.11+**, with a project-local virtual environment (`uv` or `venv`).
- **NumPy** for arrays.
- **SciPy:** `linprog` with HiGHS for the equilibrium and commitment LPs, sparse solvers for policy evaluation, and `brentq` for benchmarks.
- **Numba:** compiled, parallel simulation kernels.
- **nashpy:** meta-game equilibria.
- **matplotlib:** figures, with a shared style in `src/plotting.py`.
- **pytest:** 96 tests.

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
│   └── detection.py           # swap-regret classifier, ROC  (Phase 6, not yet built)
├── experiments/               # one script per phase (phase1_…, phase2_…, …, phase5_market_making.py)
├── figures/                   # generated figures
├── results/                   # per-session results (.npz) and headline numbers (.json)
├── tests/                     # 96 tests
├── paper/findings.md          # full research-paper-style write-up
└── README.md
```

### Getting started

```bash
uv venv && source .venv/bin/activate        # or: python -m venv .venv
pip install -e ".[dev]"
pytest                                       # 96 tests (~10 s)
python experiments/phase1_benchmarks.py      # benchmark tables + figure
python experiments/phase2_baseline.py        # 1,000-session replication (~30 s)
python experiments/phase2_sensitivity.py     # α × β grid and δ sweep (~7 min on 16 cores)
python experiments/phase3_tournament.py      # algorithm tournament (~15–30 min)
python experiments/phase3_sensitivity.py     # learning-rate and horizon robustness (~15–30 min)
python experiments/phase4_commitment.py      # commitment LPs, simulations, meta-game (~6 min)
python experiments/phase5_market_making.py   # market making across tick sizes (~2 h)
```

All experiments use fixed seeds and reproduce exactly. Every simulation script accepts `--plot-only`.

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
- Feldman, M., Lucier, B., & Nisan, N. (2016). Correlated and coarse equilibria of single-item auctions. *WINE 2016*, LNCS 10123, 131–144.
- Glosten, L. R., & Milgrom, P. R. (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. *Journal of Financial Economics*, 14(1), 71–100.
- Hansen, K. T., Misra, K., & Pai, M. M. (2021). Algorithmic collusion: Supra-competitive prices via independent algorithms. *Marketing Science*, 40(1), 1–12.
- Hartline, J. D., Long, S., & Zhang, C. (2024). Regulation of algorithmic collusion. *Proceedings of the Symposium on Computer Science and Law (CSLAW '24)*, 98–108. arXiv:2401.15794.
- Hartline, J. D., Wang, C., & Zhang, C. (2025). Regulation of algorithmic collusion, refined: Testing pessimistic calibrated regret. *CSLAW '25*. arXiv:2501.09740.
