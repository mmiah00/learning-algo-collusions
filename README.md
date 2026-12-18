# Do Learning Algorithms Collude?

When competing firms hand pricing to self-learning algorithms, can those algorithms learn to keep prices above competitive levels without communicating and without being programmed to collude?

Calvano, Calzolari, Denicolò & Pastorello (AER, 2020) showed that the answer can be yes: Q-learning agents in a repeated Bertrand duopoly learn supra-competitive prices and sustain them with reward-and-punishment behavior. This project replicates that result and then asks two follow-up questions grounded in online learning and game theory:

1. **Does the type of learning algorithm matter?** We replace Q-learning with no-regret learners (Hedge, Exp3, and a no-swap-regret learner) and test whether the kind of regret guarantee decides whether collusion emerges.
2. **Does it carry over to financial markets?** We recast the game as two market makers competing on bid-ask spreads, with adverse selection and a discrete tick grid.

The deliverable is a reproducible simulation study on a question regulators care about, tied directly to the theory of correlated equilibria, no-regret learning, and Stackelberg commitment.

> **Status:** in progress. Phases 1–4 are done: benchmarks, the Calvano replication, the no-regret algorithm tournament, and commitment without threats. The full write-up of results so far is in [paper/findings.md](paper/findings.md). See the [Roadmap](#roadmap) for what's next.

---

## Headline results

### Phase 3: no-regret learners don't collude, but firms would choose the algorithm that does

![Algorithm tournament: profit gain of each algorithm against each rival](figures/phase3_tournament.png)

Every algorithm played every other, including itself, in 100 sessions of 2 million periods.

- **Theory first.** A linear program over the stage game shows that every coarse correlated equilibrium (CCE) of the discretized pricing game has a profit gain of at most **0.117**, which is the upper grid Nash equilibrium. Learners with vanishing regret must therefore end up near competitive prices on average. In this game, external regret is enough; swap regret adds nothing.
- **No-regret learners price competitively.** Hedge, Exp3, the Blum–Mansour swap-regret learner, and FTPL reach Δ between −0.02 and 0.04 against each other. Q-learning pairs still collude (Δ = 0.83). Mixed pairings settle near the upper grid equilibrium (Δ ≈ 0.05–0.12).
- **But Q-learning is a dominant strategy.** In the meta-game where each firm picks its algorithm, Q-learning is the best response to every rival algorithm. The unique equilibrium has both firms deploy it and collude.
- **Collusion shows up as regret.** Colluding Q-learners carry about **7%** per-period regret (versus < 0.3% for no-regret learners), exactly the level the theory says is needed to sustain such prices. None of 300 checked sessions exceeds the regret-implied bound. Even badly mis-tuned no-regret learners never exceed Δ = 0.21.

<p align="center"><img src="figures/phase3_regret_frontier.png" width="49%" alt="Profit gain vs measured regret with the eps-CCE frontier"> <img src="figures/phase3_price_dynamics.png" width="49%" alt="Self-play price dynamics"></p>

The learning-rate robustness figure is [figures/phase3_learning_rates.png](figures/phase3_learning_rates.png).

### Phase 4: commitment produces high prices without threats

![Commitment against learning algorithms: predicted vs realized profit gains](figures/phase4_commitment.png)

One firm runs a learning algorithm, and its rival commits to a fixed price distribution that never reacts to anything, so it cannot threaten. The best such commitment solves a Stackelberg LP: mix two high prices (1.66 and 1.70) so that the learner's best response is 1.58, well above Nash.

- **Both firms gain, without threats.** Against all five learning algorithms, the learner earns Δ ≈ **0.80** and the committer 0.10–0.19, matching the LP prediction (0.81 / 0.19). Both beat every Nash equilibrium. The gains are lopsided toward the learner, and the two-firm average (≈ 0.47) is about half of Q-learning collusion.
- **Exact commitments are fragile.** If the learner is left exactly indifferent, real learners split across near-tied prices and the committer's gain falls to the Nash level. Commitments need a margin, and the flat profit function limits how big it can be.
- **Regret reveals the committer, not the learner.** The committer carries about 6% regret, like a colluding Q-learner, while the learner carries almost none. A test applied only to the firm running the algorithm would see nothing.
- **Commitment reshapes algorithm choice.** With "Commit" added to the menu, committing becomes the best response to every no-regret rival. Q-learning is no longer dominant, but every equilibrium is still supra-competitive: either both firms run Q-learning (Δ = 0.83), or one commits and the other learns (0.19 / 0.81).

### Phase 2: Q-learning agents learn to collude, but their strategies are not equilibria

![Impulse response to a forced one-period price cut](figures/phase2_impulse_response.png)

Two independent Q-learning agents, with no communication, learn to charge prices well above the competitive level. When one is forced to undercut, the other punishes it the next period, and both then return gradually to the high price. Over 1,000 sessions at Calvano et al.'s baseline, the replication matches the paper closely:

| | Calvano et al. (2020) | This replication |
|---|---:|---:|
| Average profit gain Δ (0 = competitive, 1 = monopoly) | 0.849 | **0.847** ± 0.007 |
| Sessions converging to a constant price / 2-cycle / longer cycle | 64% / 24% / 12% | 60% / 28% / 12% |
| Forced deviations that are unprofitable | > 95% | 96% |
| Rival's price cut in the period after a deviation | ≈ 13% | ≈ 13% |
| "Equilibrium" share (paper's one-shot deviation check) | 50.5% | 48.5% |
| Δ across the α × β grid | 0.70 – 0.90 | 0.70 – 0.89 |
| Δ at δ = 0.35 / grim-trigger δ threshold | 0.16 / ≈ 0.40 | 0.17 / 0.39 |

**New finding: the learned strategies are not equilibria, and they can be exploited.** The paper tests equilibrium by asking whether a *one-period* deviation, followed by a return to the learned strategy, pays off. We solve each firm's exact best response to its rival's learned strategy, which is a 225-state Markov decision problem.

- Only **0.2%** of sessions are Nash equilibria of the repeated game (at most 2% in any cell of the α × β grid).
- A rival who knew the learned strategy could raise its discounted profit by **16%** on average (6–24% across the grid).
- The profitable deviations take several periods and lead off the equilibrium path, to states the agents rarely explored.
- Exploitability is highest exactly where collusion is learned: it is 1–4% for myopic agents (δ ≤ 0.4) and 16–19% for δ ≥ 0.7.

So collusion between two Q-learners is robust to the one-shot price cuts it is usually tested against. It is not equilibrium behavior, which contradicts the paper's statement that there is "very little scope for exploiting the algorithms." We confirmed the profitable deviations by direct simulation, independently of the solver.

<p align="center"><img src="figures/phase2_delta.png" width="49%" alt="Profit gain vs discount factor"> <img src="figures/phase2_profit_gain.png" width="49%" alt="Distribution of profit gains"></p>

The α × β sensitivity heatmaps (profit gain, equilibrium share, exploitability) are in [figures/phase2_alpha_beta.png](figures/phase2_alpha_beta.png).

### Phase 1: stage-game benchmarks

Calvano et al. baseline (2 firms, a_i = 2, c_i = 1, a_0 = 0, μ = 0.25; 15-point grid, ξ = 0.1):

| Benchmark | Continuous | On the grid |
|---|---:|---:|
| Bertrand–Nash price | 1.4729 | 1.4665 |
| Monopoly price | 1.9250 | 1.9314 |
| Profit per firm, Nash | 0.2229 | 0.2202 |
| Profit per firm, monopoly | 0.3375 | 0.3375 |

The continuous values match the paper. **The grid has two pure Nash equilibria**, at 1.4665 and 1.5052, one on each side of the continuous Nash price. At the upper one, firms already earn a profit gain of Δ ≈ 0.12 without any collusion. Agents that settle there would look slightly collusive purely because of discretization, so later results report profit gains against both benchmarks. How many grid equilibria there are depends on the grid size m, and is not monotone in m. Figure: [figures/phase1_benchmarks.png](figures/phase1_benchmarks.png).

---

## Background: why regret guarantees matter

The literature since Calvano et al. has made regret guarantees the central question:

- **Swap regret as a collusion test.** Hartline, Long & Zhang (2024) propose auditing a seller's *calibrated* (swap) regret: a seller whose prices are close to best responses to the market conditions it faces can pass the audit, while one sustaining supra-competitive prices cannot. Hartline, Wang & Zhang (2025) refine this test and argue that external regret alone is too weak a standard. Chassang & Ortner (2023) review the wider regulatory process (detection, burden of proof, and "safe" screening tests), including AI-driven collusion.
- **One-sided guarantees are not enough.** Arunachaleswaran, Collina, Kannan, Roth & Ziani (ITCS 2025) show that if a first mover deploys a no-regret algorithm and the second mover approximately optimizes against it, monopoly-like prices can arise with no threats at all. Deploying an algorithm is a form of commitment, which is Stackelberg logic.
- **Learning market makers.** Cartea, Chang & Penalva find that learning market makers can coordinate to extract rents, and that tick size matters: a large tick obstructs competition, while a smaller tick lowers costs for liquidity takers and slows convergence.
- **Informed AI traders.** Dou, Goldstein & Ji (NBER, 2025) find that reinforcement-learning speculators can sustain supra-competitive profits without agreement, communication, or intent.
- **Historical precedent.** Christie & Schultz (1994) found that Nasdaq dealers avoided odd-eighth quotes, keeping spreads artificially wide. The market-making extension asks whether algorithms could reproduce that outcome on their own.

---

## Research questions

1. **Replication:** Do Q-learning agents reach supra-competitive prices, and do they show the reward-and-punishment patterns Calvano et al. report?
   *Yes.* Δ = 0.85, with punishments after deviations, matching the paper. But the learned strategies are not exact equilibria: an informed rival could exploit them.
2. **Regret type:** When two no-external-regret learners (Hedge, Exp3) compete, do prices stay high? When both minimize swap regret, do prices fall to competitive levels, as theory predicts?
   *In logit Bertrand, both kinds price competitively.* Every CCE of that game is near-competitive, so external regret already suffices. In the market-making game the distinction matters (Phase 5).
3. **Commitment:** Does a no-regret first mover facing an optimizing second mover produce high prices without threats, as Arunachaleswaran et al. predict?
   *Yes,* in the reversed form we test: a firm that commits to a fixed price distribution against any no-regret learner gets supra-competitive prices for both firms, with no threats.
4. **Market making:** Do learning market makers sustain wide spreads, and how does tick size change that?
   *See Phase 5 below.*
5. **Detection:** Can a regulator who observes only prices tell collusive pairs from competitive ones using measured swap regret?

---

## Methodology

### Pricing environment and benchmarks

- Two firms, logit demand, and a discrete price grid running from slightly below the Bertrand–Nash price to slightly above the monopoly price, following the Calvano et al. baseline.
- Bertrand–Nash and monopoly (joint-profit-maximizing) prices are computed both in continuous price space and on the discrete grid, since discretization can create extra equilibria.
- **Main outcome metric: profit gain**

  $$\Delta = \frac{\pi - \pi^{\text{Nash}}}{\pi^{\text{monopoly}} - \pi^{\text{Nash}}}$$

  where Δ = 0 is fully competitive and Δ = 1 is full collusion.

### Q-learning replication

- State is last period's price pair (one-period memory).
- Standard Q-learning with learning rate α, discount factor δ, and decaying ε-greedy exploration.
- Convergence follows the paper's rule: stop once each agent's greedy action has stayed unchanged for a long stretch.
- Analyses: distribution of profit gains across many independent sessions; **impulse-response tests** (force a one-period price cut after convergence and trace the response); sensitivity to α, δ, and the exploration schedule.
- **Equilibrium checks:** the paper's one-shot deviation test, plus an exact best-response test that solves each firm's optimal response to the rival's learned strategy by policy iteration. The exact test also measures exploitability: how much an informed rival could gain.

### No-regret learners and the algorithm tournament

| Algorithm | Feedback | Guarantee |
|---|---|---|
| Hedge (randomized weighted majority) | Full information: counterfactual profit of every price | No external regret |
| Exp3 | Bandit: own realized profit only | No external regret |
| Blum–Mansour wrapper around Hedge | Full information | No swap regret |
| FTPL *(optional)* | Full information | No external regret (stability-based) |

Profits are rescaled to [0, 1] so the regret bounds apply. Hedge's full-information feedback assumes the firm knows the demand model; Exp3 does not. Each result states which assumption it relies on.

Every algorithm plays every other (including itself). The resulting payoff matrix defines a **meta-game in which the strategies are algorithms**, solved for Nash equilibria via support enumeration / Lemke–Howson (`nashpy`). This answers the question a firm actually faces: which algorithm should it deploy, and does the equilibrium choice lead to high prices? External and swap regret are tracked for every agent in every pairing.

**Theoretical benchmark.** The time average of play by learners with average regret ε is an ε-CCE (external) or ε-CE (swap). Linear programs over these sets give the largest profit gain consistent with any measured regret level, which serves both as a prediction and as a check on every simulated session.

### Commitment without threats

Following Arunachaleswaran et al.:

- The **learner** deploys a learning algorithm (Hedge, Exp3, swap-regret, FTPL, or Q-learning).
- The **committer** plays a fixed mixed price distribution. A fixed distribution never reacts, so it cannot encode threats.
- The committer's optimal distribution against a best-responding learner is computed exactly with the multiple-LP Stackelberg method (one LP per candidate learner price), with an optional margin so that the learner strictly prefers its target price. A grid search over two-price mixtures confirms that simple commitments are enough.
- Outcomes: whether prices are supra-competitive, whether *both* firms beat Nash, each firm's regret, and how adding "Commit" to the menu changes the algorithm-choice meta-game.

### Market-making extension

- Two dealers each quote a half-spread on a tick grid (1/2, 1/4, 1/8, 1/16) every period.
- One liquidity taker arrives and trades with the better quote, with ties split at random.
- With probability 0.3 the taker is informed and trades only when she profits, so the dealer loses (adverse selection). Otherwise she is uninformed and trades with a probability that falls with the spread.
- Benchmarks: the zero-profit competitive half-spread (0.34) and the joint-profit-maximizing monopoly half-spread (2.0). Grid Nash equilibria and CCE/CE ranges are computed for every tick size.
- Payoffs are random. Bandit learners (Q-learning, Exp3) learn from realized profits, and full-information learners (Hedge, swap-regret) from expected counterfactual profits.
- Q-learning, Hedge, Exp3, and swap-regret dealers play themselves. We measure the best quoted spread (in price units and ticks), dealer profit gain, taker costs, regret, Q-learning convergence, and odd/even tick clustering (Christie–Schultz). Results are compared against Cartea, Chang & Penalva.

### Detecting collusion

Acting as a regulator who sees only price paths:

- Compute each firm's empirical external and swap regret from observed prices and profits.
- Label sessions collusive or competitive by profit gain, then measure how well swap regret separates them with ROC analysis.
- Document failure cases, especially the commitment experiments, where one firm has low swap regret while prices stay high.

---

## Repository structure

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
│   │   ├── match.py           # one compiled loop: any algorithm (or a fixed distribution) vs. any other, with regret tracking
│   ├── simulate.py            # parallel multi-session runner + per-session analysis
│   ├── metrics.py             # profit gain, limit cycles, impulse responses, best-response checks
│   ├── plotting.py            # shared figure style
│   ├── equilibria.py          # LPs for most/least collusive (eps-)CCE and CE
│   ├── commitment.py          # Stackelberg commitment LPs (fixed distributions vs. learners)
│   ├── tournament.py          # cross-play matrix and meta-game Nash
│   └── detection.py           # swap-regret classifier, ROC  (Phase 6)
├── experiments/               # scripts and configs for each experiment
├── figures/                   # generated figures
├── results/                   # raw learned strategies (.npz) and headline numbers (.json)
├── tests/                     # benchmarks, kernels vs. reference implementations, regret, LPs
├── paper/                     # findings.md: full research-paper-style write-up
└── README.md
```

Calvano-style sessions take millions of periods to converge. The Q-learning kernel is compiled with Numba and parallelized across sessions, so 1,000 baseline sessions (about 1.9 billion periods) run in roughly 15 seconds on 16 cores. Not-yet-built modules are marked with their phase.

---

## Getting started

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate   # or: uv venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                       # 96 tests (~10 s)
python experiments/phase1_benchmarks.py      # benchmark tables + figures/phase1_benchmarks.png
python experiments/phase2_baseline.py        # 1,000-session replication (~30 s)
python experiments/phase2_sensitivity.py     # α × β grid and δ sweep (~7 min on 16 cores)
python experiments/phase3_tournament.py      # algorithm tournament (~15–30 min)
python experiments/phase3_sensitivity.py     # learning-rate and horizon robustness (~15–30 min)
python experiments/phase4_commitment.py      # commitment LPs, simulations, meta-game (~6 min)
python experiments/phase5_market_making.py   # market making across tick sizes (~1 h)
```

All experiments use fixed seeds and reproduce exactly. Every script that runs simulations accepts `--plot-only`, which redraws figures (and rewrites summaries) from saved results.

---

## Roadmap

- [x] **Benchmarks:** logit demand, Bertrand–Nash and monopoly prices (continuous and on-grid), profit-gain metric
- [x] **Calvano replication:** Q-learning profit gains, impulse responses, sensitivity analysis, exact equilibrium checks
- [x] **No-regret tournament:** Hedge, Exp3, swap-regret, FTPL; CCE/CE bounds; cross-play matrix and meta-game equilibrium
- [x] **Commitment:** Stackelberg commitment against learners; threat-free supra-competitive prices; meta-game with commitment
- [ ] **Market making:** spread and tick-size results
- [ ] **Detection:** swap-regret classifier with ROC analysis
- [ ] **Write-up:** paper (8–12 pages) and reproducible notebooks

---

## Caveats

- **Learning design drives results.** Exploration schedules and learning rates strongly affect outcomes, so sensitivity analyses are reported alongside headline numbers.
- **Discretization** can create extra equilibria; grid-based and continuous benchmarks are reported side by side.
- **"Collusion" has several mechanisms.** High prices can come from threats, commitment, or simply poor learning. Each experiment states which mechanism it shows.
- **Simulations show what *can* happen, not what real firms do.** Findings are framed as mechanisms and policy implications.

---

## References

- Arunachaleswaran, E. R., Collina, N., Kannan, S., Roth, A., & Ziani, J. (2025). Algorithmic collusion without threats. *ITCS 2025*.
- Blum, A., & Mansour, Y. (2007). From external to internal regret. *Journal of Machine Learning Research*, 8.
- Calvano, E., Calzolari, G., Denicolò, V., & Pastorello, S. (2020). Artificial intelligence, algorithmic pricing, and collusion. *American Economic Review*, 110(10), 3267–3297.
- Cartea, Á., Chang, P., & Penalva, J. Algorithmic collusion in electronic markets: The impact of tick size. Working paper.
- Chassang, S., & Ortner, J. (2023). Regulating collusion. *Annual Review of Economics*, 15, 177–204.
- Christie, W. G., & Schultz, P. H. (1994). Why do NASDAQ market makers avoid odd-eighth quotes? *Journal of Finance*, 49(5), 1813–1840.
- Conitzer, V., & Sandholm, T. (2006). Computing the optimal strategy to commit to. *Proceedings of the 7th ACM Conference on Electronic Commerce*, 82–90.
- Dou, W. W., Goldstein, I., & Ji, Y. (2025). AI-powered trading, algorithmic collusion, and price efficiency. NBER Working Paper 34054.
- Hansen, K. T., Misra, K., & Pai, M. M. (2021). Algorithmic collusion: Supra-competitive prices via independent algorithms. *Marketing Science*, 40(1), 1–12.
- Hartline, J. D., Long, S., & Zhang, C. (2024). Regulation of algorithmic collusion. *Proceedings of the Symposium on Computer Science and Law (CSLAW '24)*, 98–108. arXiv:2401.15794.
- Hartline, J. D., Wang, C., & Zhang, C. (2025). Regulation of algorithmic collusion, refined: Testing pessimistic calibrated regret. *CSLAW '25*. arXiv:2501.09740.
