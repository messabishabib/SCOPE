# Bayesian DADP controller

**Status:** experimental research implementation, 11 December 2026
**Purpose:** replace repeated long look-ahead solves with learned storage continuation values while retaining SCOPE's coordinated short-term MILP.

## Research lineage

The controller combines two ideas:

1. The thesis ADP architecture: maintain a small set of persistent scenarios, precompute one value approximation per scenario, and update scenario probabilities online using Bayesian inference.
2. Dual approximate dynamic programming (DADP): relax the portfolio coupling with a deterministic price process so every storage asset has a one-dimensional dynamic program. Sum the local value functions to approximate the portfolio continuation value, then restore the common balance in a global forward optimization.

The deterministic and commitment-window stochastic controllers remain available as benchmarks.

## Offline value calculation

For asset $a$, scenario $\omega$, and coordination-price process $p^\omega_t$, the experimental implementation computes

$$
V^\omega_{t,a}(E)=
\min_{u_{t,a}}
\left[
c_{t,a}(u_{t,a})
+p^\omega_t(P^{ch}_{t,a}-P^{dis}_{t,a})\Delta t
+V^\omega_{t+1,a}(E')
\right].
$$

The local state is only the energy of that asset. Energy states and feasible next states are discretized; charge, discharge, or spill is derived from each transition. Assets and scenarios can therefore be evaluated independently.

Each scenario's grid-import price initializes the deterministic decomposition
price. For portfolios, projected subgradient ascent then updates one shared
balance multiplier per period. Multipliers are projected onto economically
valid bounds implied by grid exchange and shortage costs.

Linear asset subproblems may be indifferent at the optimal multiplier. The
implementation therefore averages asset energy trajectories over the latter
half of 80 iterations. This ergodic primal recovery produces a coordinated
energy target for every asset and stage. Dual learning uses at most nine energy
points per asset; the final value functions retain their separately configured,
usually finer, state grid. The best dual objective is recorded as a scenario
lower bound.

## Portfolio scarcity cuts

The separable functions can miss a shared future grid bottleneck. For each
scenario and requested continuation stage, the implementation therefore solves
a continuous relaxation of the remaining portfolio problem at selected energy
states. If $Q_t^\omega(\bar E)$ is the relaxed recourse value and
$\beta_{t,a}^\omega$ is the dual of asset $a$'s initial-energy constraint, the
resulting supporting cut is

$$
Q_t^\omega(E)\ge
Q_t^\omega(\bar E)+
\sum_a\beta_{t,a}^\omega(E_a-\bar E_a).
$$

Cuts are sampled at low-energy interior points, recovered targets, asset-axis
points, target-to-capacity edges, and the full-energy anchor. Their constants
are aligned with the separable approximation at the full-energy anchor. The
online model minimizes the maximum of these cuts, which retains the coupled
marginal value of stored energy when future import capacity binds. Cuts are
generated lazily for stage $t+1$ and cached, so a one-period API decision does
not solve recourse relaxations for the entire horizon.

This is a first DADP/SDDP hybrid, not a complete SDDP algorithm: it has no
iterative forward/backward sampling proof, and its cuts come from the convex
relaxation while binary charge/discharge logic remains in the online MILP.

## Bayesian update

The scenario set is fixed. Let $\pi_t^\omega$ be the belief that scenario $\omega$ is the persistent regime. After observing demand, renewable output, import price, and asset inflows, the controller applies

$$
\pi_{t+1}^\omega=
\frac{L(y_t\mid\omega)\pi_t^\omega}
{\sum_{\omega'}L(y_t\mid\omega')\pi_t^{\omega'}}.
$$

The implemented likelihood is a product of Gaussian observation models centered on each scenario trajectory. The configurable standard deviation is expressed as a fraction of the scenario mean. Zero base demand, renewable, or price series are omitted because their multipliers are not identifiable; explicitly modelled asset inflows remain usable observations.

As in the thesis, the posterior is not appended to a large joint dynamic-programming state. It weights scenario-specific continuation values online.

## Online coordinated decision

At decision epoch $t$, storage charge/discharge decisions $u_t$ are common to
all active scenarios because the current regime has not yet been revealed.
Grid exchange, shortage, spillage, and the next energy state are
scenario-specific recourse variables. The online problem is

$$
\min_{u_t,\,r_t^\omega}\sum_{\omega}\pi_t^\omega
\left[C_t^\omega(u_t,r_t^\omega)
+\widehat Q_{t+1}^\omega(E_{t+1}^\omega)\right].
$$

The posterior therefore weights scenario cost evaluations; it does not first
average demand, renewable output, prices, or connection availability. Each
scenario/asset value table is embedded as an adjacent-segment piecewise-linear
function. When portfolio cuts are available, their maximum replaces the
separable continuation expression and the former asset-target charging cap is
disabled so it cannot truncate a coupled scarcity decision. A negligible value
bias still resolves exact linear indifference in the separable fallback. This global solve restores the
scenario balances, grid limits, heterogeneous asset limits, and binary
charge/discharge modes. Only the value-learning layer is continuous and
decomposed.

Closed-loop execution follows:

```text
observed energy and current belief
-> retain scenario branches and assign posterior objective weights
-> solve a nonanticipative one-period MILP with piecewise continuation values
-> apply the action to realized conditions
-> update physical energy and Bayesian belief
-> repeat
```

This replaces rolling look-ahead optimization for the `bayesian_dadp` policy. The sequential execution and observation loop remains necessary.

## Implemented boundaries

- Multiple heterogeneous storage assets are supported.
- Value functions are univariate by asset and scenario.
- The online dispatch remains a portfolio MILP.
- Bayesian beliefs are recorded in every simulation step.
- Current-period uncertain inputs remain scenario-specific; posterior probabilities weight branch costs.
- Physical storage actions are common across active scenarios, while grid, shortage, spillage, and next-state variables are branch-specific.
- Future natural inflows influence the offline asset value functions; realized inflows are enforced by the simulation layer.
- Projected dual ascent, scenario lower bounds, balance residuals, and ergodic primal targets are reported in diagnostics.
- Stage-lazy portfolio LP cuts restore a coupled continuation approximation when coordination is enabled.
- `dadp_coordination_iterations=0` reproduces the original grid-import-price baseline.

The following are intentionally deferred:

- alternative bundle, L-BFGS, or ADMM coordination methods;
- price-block aggregation experiments;
- iterative forward/backward cut refinement beyond the fixed sampling design;
- calibrated large-sample Monte Carlo upper bounds beyond the seeded harness;
- calibrated likelihood models or hidden-regime transitions;
- larger exact benchmarks and perfect-information bounds;
- distributed asset-level computation.

## Controlled two-asset experiment

An automated three-period experiment exercises the portfolio policy with an
8 MWh reservoir (80% charge/discharge efficiency) and a 4 MWh battery (95%
efficiency plus variable operating cost). The normal regime has prior
probability 0.95 and a flat EUR 20/MWh price. The stress regime has prior
probability 0.05; period-zero demand is a leading indicator for a period-two
price increase to EUR 100/MWh.

All policies receive the same realized stress path. The deterministic and
fixed-prior stochastic policies do not charge at period one. Bayesian DADP
updates the stress probability from 0.05 to 1.0, charges both assets before the
price increase, and discharges both during it.

| Policy | Realized total cost | Period-one charging | Period-two discharge |
|---|---:|---|---|
| Deterministic | EUR 1,500.00 | Reservoir 0 MW; battery 0 MW | Reservoir 0 MW; battery 0 MW |
| Fixed-prior stochastic | EUR 1,500.00 | Reservoir 0 MW; battery 0 MW | Reservoir 0 MW; battery 0 MW |
| Bayesian DADP | EUR 772.22 | Reservoir 10.000 MW; battery 4.211 MW | Reservoir 6.400 MW; battery 3.800 MW |

The test independently checks each asset's state transition at every period.
This establishes multi-asset execution, coordination, Bayesian adaptation, and
an economic improvement on one deliberately distinguishable path. It is not a
statistical performance claim and does not replace out-of-sample Monte Carlo
evaluation.

## Grid-exact joint-DP benchmark

The research benchmark retains the centralized state
$(E_{reservoir},E_{battery},\pi)$ and enumerates every feasible joint action on
a 9 by 9 energy grid. It uses deterministic observation partitions: scenarios
with identical observations remain pooled, while distinguishable observations
are conditioned by exact Bayes' rule. The recurrence is exact for this finite
grid and observation model; it is not an exact solution of the continuous or
Gaussian-observation problem.

On both paths of the controlled experiment, Bayesian DADP matches the joint-DP
policy:

| Realized path | Joint DP | Bayesian DADP | Realized gap |
|---|---:|---:|---:|
| Normal | EUR 440.00 | EUR 440.00 | EUR 0.00 |
| Stress | EUR 772.22 | EUR 772.22 | EUR 0.00 |

The exact prior-weighted benchmark value is EUR 456.61. The zero gap confirms
that the separable approximation loses no policy value in this deliberately
small case.

A companion competition case lowers period-two demand from 12 MWh to 6.2 MWh,
below the portfolio's combined discharge capability. Without learned prices,
the local value functions value the same future demand independently and fill
both assets. Dual learning reduces the stress-period multiplier from the raw
EUR 100/MWh import price to EUR 30.91/MWh. Ergodic recovery targets 3 MWh in the
reservoir and 4 MWh in the battery.

| Competition case | Realized cost | Gap to joint DP |
|---|---:|---:|
| Joint DP | EUR 467.22 | EUR 0.00 |
| DADP, zero coordination iterations | EUR 588.42 | EUR 121.20 (25.9%) |
| DADP, 80 coordination iterations | EUR 467.22 | EUR 0.00 |

The learned dual lower bound is EUR 467.03 and the feasible policy costs EUR
467.22, leaving a EUR 0.20 certificate gap (about 0.04%). The averaged balance
residual is below numerical tolerance. This closes the deliberately constructed
competition case, but binding grid constraints, non-aligned inflows, noisier
observations, longer horizons, and more assets remain outside this benchmark.

## Seeded out-of-sample validation harness

`optimization/benchmarks/validation.py` generates reproducible three-period,
two-asset cases and evaluates every policy on the same realized paths. The
generator varies future demand relative to combined storage capacity,
charge/discharge efficiencies, stress prior probability, stress-price
severity, grid capacity and derating, Bayesian likelihood width, and additive
observation noise. The harness compares:

- the finite-grid centralized joint DP;
- DADP with projected dual coordination;
- DADP with zero coordination iterations;
- the commitment-window stochastic rolling policy; and
- the deterministic rolling policy.

It exports path-level CSV and a structured JSON report. Reported diagnostics
include realized cost, signed and nonnegative excess-cost gaps, case-level
expected gaps with a normal 95% confidence interval, median and 95th-percentile
path gaps, offline and online runtime, state and bus residuals, operating-limit
violations, coordination residuals, and scenario dual bounds. The acceptance
gate applies the 2% median and 5% 95th-percentile targets only to noiseless paths
that share the joint DP's finite-observation assumption.

Run the maintained sweep from `backend/`:

```powershell
python scripts/validate_bayesian_dadp.py `
  --json ..\work\dadp-validation.json `
  --csv ..\work\dadp-validation.csv
```

The six-seed run on 15 December 2026 passes the defined noiseless gate after
adding stage-lazy portfolio recourse cuts. The noiseless median and 95th-
percentile excess costs are both 0%, and all physical residuals remain below
numerical tolerance. Across all 12 paths, the median excess is 0% and the 95th
percentile is 8.04%; mean expected excess is 2.09%. The earlier seed-0
binding-grid failure is removed because the cut envelope preserves the shared
scarcity value that the separable curves lost. Some policies cost less than the
9 by 9 joint-DP benchmark because the online MILP has continuous actions; the
gate measures nonnegative excess rather than treating that discretization
advantage as an error. The next research task is a larger calibrated sweep and
adaptive forward/backward cut refinement, not more storage physics or another
change to Bayesian updating.

## Acceptance sequence

1. Verify Bayesian normalization and learning on analytically distinguishable scenarios.
2. Verify that a high future price produces a positive continuation value and a rational current charge decision.
3. Compare deterministic, commitment-window stochastic, and Bayesian-DADP policies on the same realized path.
4. Add a two-asset exact joint-DP benchmark on a small grid.
5. Improve the deterministic decomposition-price process and report lower/upper bounds.
6. Run seeded out-of-sample validation with confidence intervals, tail gaps, residuals, and runtime diagnostics.
7. Replace posterior-mean current-stage balancing with a scenario-feasible nonanticipative current action.
8. Replace local linear marginal credits with complete piecewise-linear continuation functions.
9. Improve the coordination/value approximation for binding-grid scarcity and rerun a larger calibrated sweep.

Steps 1-9 are implemented and covered by automated regression tests. The
six-seed gate passes, but the prototype should not be presented as production
DADP until the result holds on a larger calibrated sample and adaptive cut
refinement is tested on longer horizons and larger portfolios.
