# Bayesian DADP controller

> **Classification:** Research / experimental controller
>
> **Parent:** [SCOPE documentation](README.md)
>
> **Source of truth for:** the Bayesian DADP algorithm, benchmark methodology,
> validation commands, and measured results

**Status:** experimental research implementation, 28 December 2026
**Purpose:** replace repeated long look-ahead solves with learned storage continuation values while retaining SCOPE's coordinated short-term MILP.

New readers should begin with the
[plain-language DADP overview](README.md#bayesian-dadp-in-plain-language). This
document records the technical algorithm and validation contract.

## One-minute explanation

The controller estimates the future value of energy before real-time operation.
It does this separately for each asset and scenario so the calculation remains
small. During operation, one portfolio optimization combines those estimates,
chooses the current action, observes what happened, and updates the probability
of each scenario.

The method is approximate because the future-value calculation is decomposed.
A small centralized two-asset dynamic program is therefore used as a reference.
On noisy paths, both controllers receive the same observations and apply the
same Bayesian update, so the comparison measures approximation error rather
than an information advantage.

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

The research harness also exposes an opt-in `polyak` coordination method. It
uses the best feasible recovered trajectory as an upper estimate and limits
the ordinary diminishing step by half of the current primal-dual gap divided
by the squared balance residual. The ordinary `subgradient` method remains the
default. A focused heterogeneous test improved the 5-asset seed-0 expected gap
from 5.88% to 1.23%, but the 10-asset seed-0 result remained essentially
unchanged at 6.69%. Polyak coordination is therefore a diagnostic research
option, not a validated replacement.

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

An opt-in adaptive variant adds cuts at the current portfolio energy and at
the lower and upper portfolio states reachable in one period. These extra cuts
are generated for the active scenario and stage but are not cached, so one
evaluated path cannot influence a later path through evaluation order. The
base cuts and their alignment remain unchanged.

The full heterogeneous seeds 0–9 sweep passed the 5% probability-weighted
cost-to-dual-bound gate in all 20 cases with adaptive cuts. Mean gaps were
1.48% for five assets and 1.94% for ten, with a 3.57% worst case and a maximum
physical residual of $1.41\times10^{-13}$ MWh. This sweep reused the seeds
that informed development of the cuts. An independent holdout on seeds
200–209 passed the same gate in all 20 cases, with mean gaps of 2.50% and
1.74% for five and ten assets, respectively; the worst case was 4.71%.
Adaptive mean expected costs were EUR 14,815 and EUR 29,410, compared with
EUR 26,866 and EUR 53,837 for six-period Bayesian rolling. Adaptive cuts
remain opt-in.

Portfolio reports record complete online path wall time as well as solver
time and offline training. Wall time includes lazily generated base cuts and
adaptive cuts. Base cuts are cached across scenario paths within each trained
policy, so path timings should be interpreted with the evaluation order in mind.

An experimental `--reuse-recourse-solver` option retains one relaxed model
while evaluating multiple cut reference states. On seeds 200, 202, and 205,
mean online path time fell from approximately 102 to 22 seconds with five
assets, and from 294 to 64 seconds with ten. However, the reused solver can
choose different duals at degenerate solutions and thereby change the policy:
for ten assets on seed 205 the gap increased from 1.06% to 5.61% and expected
shortage from 0.022 to 1.340 MWh. Five of six cases passed the 5% gate. Reuse
is disabled by default and has not passed validation as a replacement for the
original cut generation. These seeds were used to assess the optimization and
are no longer an independent holdout for it.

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

The implemented likelihood is a product of Gaussian observation models centered on each scenario trajectory. For demand, renewable output, and price, the configurable standard deviation is expressed as a fraction of the common base forecast. This matches a common sensor-error model and the validation noise generator; using the scenario mean here would silently assign a different measurement variance to every hypothesis. Zero base demand, renewable, or price series are omitted because their multipliers are not identifiable. Explicitly modelled asset inflows remain usable observations and use scenario-specific scales because their generated noise is relative to realized inflow. This distribution is an energy-model assumption, not a direct transcription of the thesis: the thesis uses a Poisson likelihood for integer patient arrivals with scenario-dependent mean $\lambda_t^\omega$. Both models use the same recursive finite-scenario Bayes structure, but their likelihoods reflect different observation types.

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
- broader Monte Carlo upper bounds beyond the two-asset matched-information benchmark;
- correlated or heavy-tailed likelihood models and hidden-regime transitions;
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

## Matched-information noisy joint-DP benchmark

For noisy validation paths, a second centralized benchmark retains the joint
state $(E_{reservoir},E_{battery},\pi)$ and the same finite energy/action grid,
but replaces deterministic observation partitions with Gaussian observation
integration. Independent informative signals are integrated using Gauss-Hermite
quadrature; each resulting observation is passed through the same
`update_probabilities` function and likelihood width used by DADP. During
realized-path evaluation, the centralized benchmark and DADP receive the exact
same seeded observation vector.

The maintained default is five quadrature nodes per informative observation
channel. Scenario-invariant signals are omitted from integration because their
likelihood factors cancel in Bayes' rule. The current research implementation
allows at most three informative channels per period to prevent tensor-product
growth. It is exact for its finite energy/action grid, but it is a quadrature
approximation—not an exact solution of the continuous Gaussian-observation
problem.

## Seeded out-of-sample validation harness

`optimization/benchmarks/validation.py` generates reproducible configurable-
horizon, two-asset cases and evaluates every policy on the same realized paths.
The generator varies future demand relative to combined storage capacity,
charge/discharge efficiencies, stress prior probability, stress-price
severity, grid capacity and derating, and additive observation noise. By
default the Bayesian likelihood width matches the injected noise; a separate
`--misspecified-beliefs` mode deliberately randomizes it. The harness compares:

- the deterministic-observation finite-grid centralized joint DP;
- the matched-information Gaussian-quadrature joint DP on noisy paths;
- DADP with projected dual coordination;
- DADP with zero coordination iterations;
- the commitment-window stochastic rolling policy; and
- the deterministic rolling policy.

It exports path-level CSV and a structured JSON report. Reported diagnostics
include realized cost, signed and nonnegative excess-cost gaps, case-level
expected gaps with a normal 95% confidence interval, median and 95th-percentile
path gaps, offline and online runtime, state and bus residuals, operating-limit
violations, coordination residuals, scenario dual bounds, final true-scenario
probability, Brier score, and posterior log loss. The acceptance gate applies
the 2% median and 5% 95th-percentile targets to every DADP path using the
centralized reference with matching information: deterministic joint DP on
noiseless paths and Gaussian-quadrature joint DP on noisy paths.

The default horizon remains three periods for backward compatibility. Set
`--horizon-periods` to move the stress event farther into the future. Horizons
above three insert alternating shared low/high price opportunities between the
initial Bayesian signal and terminal stress event. Those common prices force
repeated storage cycling without adding scenario information or extra
observation branches to the noisy joint DP.

Run the maintained 100-case gate from `backend/`:

```powershell
python scripts/validate_bayesian_dadp.py `
  --seed-count 100 `
  --skip-zero-coordination `
  --skip-operational-baselines `
  --benchmark-quadrature-points 5 `
  --json ..\work\dadp-matched-information-0-99.json `
  --csv ..\work\dadp-matched-information-0-99.csv
```

The likelihood correction and matched-information benchmark were selected on
seeds 0-99 and checked without further tuning on seeds 100-199. Calibration and
holdout overall path p95 are 0.48% and 0.54%; noiseless p95 values remain 0.085%
and 0.30%. For the 5% noise stratum they are 0.49% and 0.50%, and for the 10%
noise stratum they are 0.71% and 0.90%. Mean probability assigned to the
realized scenario is 97.26% and 97.28%, while mean Brier scores are 0.0362 and
0.0359. Maximum physical residual remains 1.78e-15 MWh. The earlier 6.64% and
2.41% noisy p95 values were primarily comparisons against an exact-information
controller and should not be interpreted as DADP approximation error.

On noisy representative seeds 2, 5, and 8, increasing quadrature from three to
five nodes changes optimal expected benchmark cost by 0.08% to 0.16% and leaves
the realized path costs unchanged. The five-node result is therefore maintained
for the controlled experiment; richer observation sets still need a separate
convergence audit.

The first longer-horizon milestone uses the same fixed settings on independent
six-period samples. Seeds 0-29 give 0% median and 0.97% p95 excess cost, while
untouched seeds 100-129 give 0% median and 0.10% p95. Maximum physical
residuals are 8.88e-15 and 3.55e-15 MWh. Three-seed scaling checks at 12 and 24
periods give p95 values of 0.47% and 0.24%; these are smoke tests, not broad
statistical claims. At 24 periods, noisy joint-DP training averages 34.5
seconds per case, compared with 2.1 seconds for DADP training.

One small calibration stratum deserves caution: the 5% stress-prior group has
only eight paths and a 13.49% within-stratum p95. The corresponding 16-path
holdout stratum has 0% p95. This conflicting small-sample tail is not visible in
the overall gate and should be monitored in broader six-period samples rather
than interpreted as either a confirmed failure or a resolved issue.

### Heterogeneous portfolio scaling

The separate `portfolio_scaling.py` harness expands the controlled case to 3,
5, and 10 heterogeneous storage assets while preserving demand and finite-grid
capacity relative to total storage capacity. It reports DADP training and
online runtime, operating cost, unserved energy, physical residuals,
coordination residuals, and scenario-wise dual lower bounds. The lower-bound
gap is a conservative certificate, not an exact approximation error.

On seeds 0-2 at six periods, DADP mean expected cost is EUR 1,164, EUR 1,703,
and EUR 3,028 for 3, 5, and 10 assets. The corresponding stochastic-rolling
costs are EUR 1,190, EUR 1,753, and EUR 3,147; deterministic rolling costs are
EUR 1,685, EUR 2,715, and EUR 4,676. Mean DADP training time rises from 1.15
seconds at 3 assets to 1.44 seconds at 5 and 3.12 seconds at 10. Mean online
solver time rises from 0.75 to 1.28 and 1.47 seconds per path. Maximum physical
residual is 1.30e-14 MWh.

The expected cost-to-dual-bound gaps are 15.2%, 16.2%, and 19.4%. These loose
bounds do not establish near-optimality, even though DADP outperforms both
rolling controls in this small sample. A generic centralized DP also executes
a three-period, three-asset case on a 3 by 3 by 3 energy grid (27 joint energy
states), confirming that every stage returns one action per asset. Because its
coarse discrete actions differ from the continuous DADP actions, it is a
structural sanity check rather than a cost-quality comparison.

Run the scaling check from `backend/`:

```powershell
python scripts/validate_bayesian_dadp_portfolio.py `
  --seeds 0 1 2 `
  --asset-counts 3 5 10 `
  --horizon-periods 6 `
  --json ..\work\portfolio-scaling-h6.json `
  --csv ..\work\portfolio-scaling-h6.csv
```

### Longer horizon with six-period rolling lookahead

The 24-period comparison deliberately limits both rolling controllers to a
six-period lookahead and one-period commitment. Fixed-prior stochastic rolling
still optimizes all scenarios; it does not use a mean scenario. A new Bayesian
stochastic-rolling comparator solves the same six-period stochastic model but
updates scenario probabilities from exactly the same observations and Gaussian
likelihood used by DADP. This separates Bayesian learning from the effect of
the DADP continuation approximation.

On seeds 0-2, the mean expected costs are:

| Assets | Fixed stochastic rolling | Bayesian stochastic rolling | Bayesian DADP |
|---:|---:|---:|---:|
| 3 | EUR 4,339.07 | EUR 4,305.57 | EUR 4,304.38 |
| 5 | EUR 6,355.15 | EUR 6,291.64 | EUR 6,294.03 |
| 10 | EUR 11,345.78 | EUR 11,225.70 | EUR 11,218.08 |

DADP improves on fixed-prior stochastic rolling by approximately 0.80%, 0.96%,
and 1.13%. Once the rolling policy receives the same Bayesian update, however,
DADP differs by only -0.028%, +0.038%, and -0.068%, where a positive value
means DADP costs more. The policies are therefore economically indistinguishable
on this sample. Bayesian learning explains almost all of the improvement over
fixed-prior rolling; the learned DADP continuation values add no material cost
advantage under the present six-period window and storage-duration assumptions.

Mean DADP offline training takes 2.89, 4.86, and 12.72 seconds for 3, 5, and 10
assets. Its cumulative online solver time per realized path is 2.13, 3.88, and
4.78 seconds, compared with 1.00, 1.73, and 2.26 seconds for Bayesian stochastic
rolling. DADP is therefore slower in this implementation. Expected
cost-to-dual-bound gaps are 7.6%, 9.9%, and 15.4%; maximum physical residual is
1.07e-13 MWh.

Run the comparison with:

```powershell
python scripts/validate_bayesian_dadp_portfolio.py `
  --seeds 0 1 2 `
  --asset-counts 3 5 10 `
  --horizon-periods 24 `
  --rolling-lookahead-periods 6 `
  --json ..\work\portfolio-scaling-h24-l6.json `
  --csv ..\work\portfolio-scaling-h24-l6.csv
```

This result does not invalidate DADP, but it changes the research question.
The next experiment must use mechanisms whose value extends beyond six periods,
such as seasonal water value, long-duration storage, delayed inflows, or terminal
scarcity outside the rolling window. Without such a mechanism, Bayesian rolling
is currently the simpler controller with equivalent economic performance.

### Long-duration scarcity beyond the rolling window

The next controlled experiment uses 48 periods and three heterogeneous assets:
a 36 MWh reservoir limited to 1.5 MW charging, a 12 MWh medium-duration store,
and a 6 MWh battery. In the stress scenario, the grid is derated from 10 MW to
3 MW for periods 36-47. Four noisy demand signals gradually identify that
scenario. With a six-period lookahead, rolling control first sees the derating
at period 31—too late to fill the slow reservoir.

The experiment exposed and corrected an important grid approximation error.
When an asset's one-period reachable energy change was smaller than one global
energy-grid step, the local DP previously had no nonzero charge candidate. The
transition generator now retains global grid points but also adds the exact
minimum and maximum reachable next states. A regression test covers the slow
reservoir case.

Across noisy observation seeds 0-2:

| Policy | Mean expected cost | Expected unserved energy | Energy stored before scarcity is visible |
|---|---:|---:|---:|
| Bayesian DADP | EUR 8,748.58 | approximately 0 MWh | 7.40 MWh |
| Bayesian stochastic rolling | EUR 16,467.80 | 8.02 MWh | 0 MWh |
| Fixed-prior stochastic rolling | EUR 16,584.98 | 8.10 MWh | 0 MWh |
| Deterministic rolling | EUR 19,148.40 | 10.80 MWh | 0 MWh |

The energy column is probability-weighted across normal and stress paths. On
the realized stress paths, DADP stores 24.66 MWh on average before the event
enters the rolling window and eliminates shortage to numerical tolerance.
DADP reduces expected cost by 46.87% relative to Bayesian rolling. Both adaptive
policies finish with about 99.998% mean probability on the realized scenario,
so the difference comes from long-horizon continuation value rather than an
information advantage. Mean DADP training time is 9.25 seconds and cumulative
online solve time is 2.66 seconds per path, versus 2.45 seconds for Bayesian
rolling. The stress-path finite-grid dual gap averages 2.90%, and maximum
physical residual is 8.88e-16 MWh.

Run the controlled sample with:

```powershell
python scripts/validate_bayesian_dadp_portfolio.py `
  --case-design long-duration-scarcity `
  --seeds 0 1 2 `
  --rolling-lookahead-periods 6 `
  --json ..\work\long-duration-scarcity-seeds0-2.json `
  --csv ..\work\long-duration-scarcity-seeds0-2.csv
```

This establishes the intended use case for DADP: it can carry a scarcity value
from outside the online optimization window into current storage decisions.
It remains a controlled three-seed result, not evidence for arbitrary seasonal
systems or forecast-error distributions.

### Replicated long-duration sensitivity sweep

The long-duration generator now exposes scarcity duration and severity, stress
prior, signal strength, observation noise, and reservoir capacity and power as
explicit parameters. The pre-registered gate requires at least 5% median saving,
no seed more than 1% worse than Bayesian rolling, no additional expected
shortage, physical residual at most 1e-8 MWh, and finite-grid dual gap at most
5%.

The one-at-a-time variants use noisy observation seeds 0-9 and the maintained
17 by 9 grids. Intervals are two-sided 95% Student-t intervals across seeds:

| Variant | Mean DADP / rolling cost | Mean saving (95% CI) | Worst-seed saving | DADP / rolling unserved energy | Gate |
|---|---:|---:|---:|---:|---|
| Milder derating: 45% grid availability | EUR 8,708.76 / EUR 12,129.43 | 28.20% (27.89-28.51%) | 27.58% | 0 / 3.55 MWh | Pass |
| Lower stress prior: 10% | EUR 8,676.24 / EUR 11,199.27 | 22.52% (22.00-23.04%) | 21.26% | 0 / 2.62 MWh | Pass |
| Weaker signal and doubled noise | EUR 8,912.72 / EUR 16,568.68 | 46.21% (46.2071-46.2078%) | 46.2067% | 0 / 8.10 MWh | Pass |

Across all variants, maximum physical residual is 2.93e-15 MWh. Maximum
finite-grid dual gaps are 0.43%, 0.29%, and 2.96%, respectively. Bayesian
rolling stores no energy before scarcity becomes visible; DADP does. Every
variant passes every gate, strengthening the mechanism claim across the sampled
observation noise paths. This still does not establish performance for arbitrary
physical parameters or historically observed forecast errors.

### Twelve-period rolling-lookahead boundary

A separate boundary test on seeds 0-2 doubles Bayesian rolling lookahead from
six to 12 periods while leaving the 48-period case unchanged:

| Policy | Mean expected cost | Mean expected unserved energy | Mean online time per path | Mean offline training time |
|---|---:|---:|---:|---:|
| DADP | EUR 8,748.58 | approximately 0 MWh | 2.20 s | 6.94 s |
| Bayesian rolling, 12-period lookahead | EUR 13,557.71 | 5.00 MWh | 3.47 s | none |

DADP saves 35.43% on average, with a two-sided 95% Student-t interval of
30.23-40.62% and a worst-seed saving of 33.01%. Maximum physical residual is
8.88e-16 MWh and maximum finite-grid dual gap is 0.88%, so every acceptance
condition passes. Compared with the six-period result, rolling shortage falls
from 8.02 to 5.00 MWh and the DADP advantage falls from 46.87% to 35.43%.
Longer lookahead therefore helps rolling control, but 12 periods still do not
provide enough advance time to charge the slow reservoir fully.

The earlier stopped combined run reflected the total cost of executing several
experiments serially; it was not evidence that the 12-period comparator itself
had pathological runtime. This three-seed screen is a controlled boundary test,
not a broad runtime or production-performance claim.

Reproduce the boundary test with:

```powershell
python scripts/validate_bayesian_dadp_robustness.py `
  --preset full `
  --experiments lookahead_12 `
  --seeds 0 1 2 `
  --checkpoint-dir ..\work\dadp-lookahead12-checkpoints `
  --json ..\work\dadp-lookahead12-seeds0-2.json `
  --csv ..\work\dadp-lookahead12-seeds0-2.csv
```

### Long-duration portfolio scaling

The maintained scarcity design can now be generated with 3, 5, or 10 assets.
For larger portfolios, each of the reservoir, medium-duration, and battery
archetypes is split into multiple assets. Aggregate demand, grid capacity,
storage energy, and charge/discharge power all scale by `asset_count / 3`, so
larger cases do not receive free storage capacity.

Across observation seeds 0-2 with six-period Bayesian rolling lookahead:

| Assets | Mean DADP / rolling cost | DADP saving | DADP / rolling expected shortage | Mean dual gap | Mean DADP training | Mean DADP / rolling online time |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | EUR 14,635.61 / EUR 27,576.22 | 46.93% | 0.056 / 13.50 MWh | 1.25% | 10.11 s | 2.98 / 2.59 s per path |
| 10 | EUR 29,499.71 / EUR 55,022.50 | 46.39% | 0.35 / 26.87 MWh | 2.03% | 23.54 s | 5.79 / 4.57 s per path |

Maximum physical residual is 1.78e-15 MWh at 5 assets and 3.55e-15 MWh at 10
assets. The economic advantage remains close to the three-asset result, while
training and online time rise approximately with portfolio size. The small
nonzero DADP shortage also grows with scale, so this is evidence that the
mechanism survives decomposition—not a proof of exact optimality or arbitrary
portfolio scalability.

Reproduce an individual size with:

```powershell
python scripts/validate_bayesian_dadp_portfolio.py `
  --case-design long-duration-scarcity `
  --asset-counts 10 `
  --seeds 0 1 2 `
  --rolling-lookahead-periods 6 `
  --skip-fixed-rolling-baselines `
  --json ..\work\long-duration-scarcity-a10-seeds0-2.json `
  --csv ..\work\long-duration-scarcity-a10-seeds0-2.csv
```

### Heterogeneous portfolio robustness

The proportional split is not the final robustness claim. A harder fixed
portfolio varies asset sizes by +/-25%, charge and discharge efficiencies by
+/-3 percentage points, and variable operating costs by +/-30% within each
storage archetype. Size factors are centered, so aggregate energy capacity and
charge/discharge power remain identical to the proportional 5- and 10-asset
cases. Only the internal allocation and economics change.

The checkpointed seeds 0-9 sweep gives:

| Assets | Mean DADP / rolling cost | Mean / worst DADP saving | DADP / rolling expected shortage | Mean / maximum pathwise dual gap | Physical residual | Outcome |
|---:|---:|---:|---:|---:|---:|---|
| 5 | EUR 15,508.27 / EUR 26,923.95 | 42.40% / 39.61% | 0.97 / 12.83 MWh | 7.23% / 41.60% | 1.78e-15 MWh | Partial pass |
| 10 | EUR 30,747.82 / EUR 53,998.57 | 43.04% / 40.66% | 1.61 / 25.80 MWh | 6.31% / 39.85% | 3.55e-15 MWh | Partial pass |

The practical policy result generalizes: every sampled seed retains a material
cost advantage, shortage is much lower, and physical feasibility remains at
numerical tolerance. The optimality certificate does not generalize. The
existing gate requires a maximum finite-grid dual gap of at most 5%, whereas
some stress-scenario paths now approach 40%. This does not show that DADP is
poor; it shows that the current decomposed lower bound becomes too weak under
heterogeneity to quantify proximity to the unknown optimum.

The sweep was run in independent workers after checkpointing the first seeds.
Runtime values from this batch are therefore not used for comparison. Every
case has a signature-validated atomic checkpoint, and a final resume-only pass
verified all 20 checkpoints before building the aggregate report.

Reproduce or resume with:

```powershell
python scripts/validate_bayesian_dadp_portfolio.py `
  --case-design long-duration-scarcity `
  --heterogeneous-assets `
  --asset-counts 5 10 `
  --seeds 0 1 2 3 4 5 6 7 8 9 `
  --rolling-lookahead-periods 6 `
  --skip-fixed-rolling-baselines `
  --checkpoint-dir ..\work\dadp-heterogeneous-scaling-checkpoints `
  --json ..\work\long-duration-heterogeneous-a5-a10-seeds0-9.json `
  --csv ..\work\long-duration-heterogeneous-a5-a10-seeds0-9.csv
```

Run an individual, checkpointed screen with:

```powershell
python scripts/validate_bayesian_dadp_robustness.py `
  --preset first-batch `
  --experiments mild_scarcity low_stress_prior weak_signal `
  --seeds 0 1 2 3 4 5 6 7 8 9 `
  --checkpoint-dir ..\work\dadp-robustness-multiseed-checkpoints `
  --json ..\work\dadp-robustness-seeds0-9.json `
  --csv ..\work\dadp-robustness-seeds0-9.csv
```

Run the six-period calibration sample with:

```powershell
python scripts/validate_bayesian_dadp.py `
  --seed-count 30 `
  --horizon-periods 6 `
  --skip-zero-coordination `
  --skip-operational-baselines `
  --benchmark-quadrature-points 5
```

Run the untouched holdout with `--seed-start 100 --seed-count 100`. Use
`--misspecified-beliefs` to measure sensitivity to an incorrectly configured
measurement standard deviation; do not combine that stress test with the
calibrated performance claim.

The centralized reference is exact only on its configured energy grid. Run the
slower convergence audit separately:

```powershell
python scripts/validate_bayesian_dadp.py `
  --seeds 0 `
  --skip-zero-coordination `
  --skip-operational-baselines `
  --convergence-grids 9 17 25 `
  --convergence-seeds 0 2 6 `
  --convergence-json ..\work\joint-dp-convergence.json `
  --convergence-csv ..\work\joint-dp-convergence.csv
```

For the derated, rated, and unlimited representatives, the change in expected
cost from 17 to 25 grid points is 0.39%, 0.11%, and 0%, respectively. Some DADP
paths can still cost less than the grid benchmark because the online MILP has
continuous actions; the gate records signed gaps and uses nonnegative excess
for acceptance rather than treating this discretization advantage as an error.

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
10. Align likelihood and measurement-noise scales, report posterior calibration, and verify on untouched holdout seeds.
11. Add a centralized noisy-observation benchmark using the same likelihood and realized measurements as DADP.
12. Parameterize the controlled horizon, add repeated cycling opportunities, and verify independent six-period calibration and holdout samples plus 12/24-period scaling cases.
13. Generalize the tiny exact-observation benchmark to small portfolios and run heterogeneous 3/5/10-asset feasibility, runtime, control-policy, and dual-bound checks.
14. Compare DADP with fixed-prior and Bayesian stochastic rolling over 24 periods using a six-period rolling lookahead and common observations.
15. Add a 48-period long-duration scarcity case, correct sub-grid reachable actions, and verify that DADP prepares before scarcity enters the six-period rolling window.

Steps 1-15 are implemented and covered by automated regression tests. The
calibration and holdout gates and representative energy-grid and quadrature
audits pass, but the prototype should not be presented as production DADP until
broader portfolio samples, full-day cases, tighter scalable certificates, and
empirically estimated likelihoods are tested. Adaptive cut refinement remains
a candidate for structural errors found in those extensions.
