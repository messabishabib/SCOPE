---
title: "Energy Storage Optimization Model and Scientific Development Roadmap"
subtitle: "Current Formulation, Validation Framework, and Upgrade Path"
author: "SCOPE Decision Support Platform"
date: "2026-12-30"
date-format: "D MMMM YYYY"
---

**Model baseline:** frozen multi-asset stochastic dispatch from 3 December 2026, plus an experimental Bayesian-DADP controller and research validation status updated 30 December 2026

**Audience:** developers, model reviewers, energy-system analysts, and future contributors  
**Purpose:** define the implemented mathematical model, explain how it is solved and validated, and establish a controlled path toward a multistage dynamic model.

> **Classification:** Research / scientific status and plans
>
> **Parent:** [SCOPE documentation](README.md)
>
> **Source of truth for:** model review, current limitations, research
> milestones, deferred work, and change history

## How to read this document

If you are new to SCOPE, read the [documentation home](README.md)
first. This document is the detailed scientific reference.

The main points are:

- the stable energy baseline optimizes several storage assets over one shared
  electricity balance;
- deterministic and scenario-based rolling controllers remain available;
- Bayesian DADP is a separate experimental controller for sequential decisions;
- small centralized dynamic programs are used only to measure approximation
  error;
- three- and six-period controlled tests pass, with 12- and 24-period scaling
  checks; a first heterogeneous 3/5/10-asset check is feasible but has loose
  lower-bound certificates.

Readers interested only in current status can skip to
[Development roadmap](#development-roadmap). Readers reviewing equations should
continue with [Model scope](#model-scope) and the formulation sections.

## Abstract

The SCOPE energy module coordinates multiple storage assets connected to a common electricity balance. Each asset has independent energy and power limits, efficiencies, operating costs, initial energy, and terminal requirements. The module supports a deterministic mixed-integer linear program and a finite-scenario stochastic extensive-form model. It also implements receding-horizon execution: the model is solved repeatedly from observed storage states, only the first action is applied, and the portfolio is reoptimized when new information becomes available.

The established stochastic formulation is a stochastic model-predictive controller, but it is not a full multistage stochastic dynamic program. Physical actions are shared across scenarios only during a configurable commitment window; after that window, each scenario has independent recourse with knowledge of its complete trajectory. An experimental Bayesian-DADP strategy now provides a distinct dynamic controller: it precomputes scenario- and asset-specific univariate value approximations, improves deterministic coordination prices by projected dual ascent, recovers averaged primal energy targets, updates finite-scenario beliefs from observations, and executes a scenario-branched nonanticipative one-period MILP with piecewise learned continuation values. Stage-lazy portfolio LP cuts now restore shared scarcity values when a future grid connection binds. Independent three- and six-period calibration and holdout gates pass against a centralized matched-information benchmark, posterior calibration is measured, and energy-grid and observation-quadrature convergence are quantified. Small 12- and 24-period checks also pass. A first 3/5/10-asset experiment remains feasible, while a 24-period repeated-cycle test finds DADP equivalent to faster Bayesian rolling. In contrast, a 48-period slow-reservoir scarcity case shows a 46.87% DADP cost reduction when the consequence lies beyond the rolling window; proportional 5/10-asset replications retain 46.93%/46.39% savings. Broader samples, tighter scalable bounds, and empirical likelihood estimation remain outstanding.

The operational baseline is now intentionally frozen. A controlled long-
duration case now demonstrates value beyond the six-period rolling window. The
active path is to evaluate 15-minute historical data, support negative prices,
and estimate the observation model from historical forecast errors. Explicit
scenario trees and full SDDP remain alternative research directions rather than
immediate tasks.

## Model scope

The model represents a portfolio of storage assets behind one common system balance. An asset may represent pumped hydro, a battery, or another technology that can consume electrical energy when charging and supply electrical energy when discharging.

The current scope includes:

- multiple independently constrained storage assets;
- deterministic and finite-scenario stochastic dispatch;
- hourly or other constant-duration time intervals;
- grid imports and exports with optional ratings, time-varying availability, deratings, and outages;
- renewable generation and curtailment;
- unserved energy with a penalty;
- asset-specific natural inflows in stochastic studies;
- asset- and scenario-specific optimized inflow spillage with an explicit penalty;
- asset-specific terminal energy opportunity values with a project-level compatibility fallback;
- rolling-horizon reoptimization from observed asset states;
- closed-loop comparison of deterministic and stochastic policies;
- independent post-solve validation of the principal physical equations.

All assets are currently connected to the same unconstrained electrical bus. The model does not yet determine nodal flows, congestion, losses, or locational prices. It is a portfolio dispatch model rather than a transmission-network model.

## Mathematical notation

### Sets and indices

| Symbol | Meaning |
|---|---|
| $a \in \mathcal A$ | Storage asset |
| $t \in \mathcal T=\{0,\ldots,H-1\}$ | Dispatch interval |
| $t \in \mathcal T^+=\{0,\ldots,H\}$ | Storage-state boundary |
| $\omega \in \Omega$ | Uncertainty scenario |

### Principal parameters

| Symbol | Meaning | Unit |
|---|---|---|
| $D_{\omega,t}$ | Demand | MWh |
| $R_{\omega,t}$ | Available renewable energy | MWh |
| $\pi^{in}_{\omega,t}$ | Grid import price | currency/MWh |
| $\pi^{out}_{\omega,t}$ | Grid export price | currency/MWh |
| $\overline G^{in},\overline G^{out}$ | Optional grid import/export connection ratings | MW |
| $A^{in}_{\omega,t},A^{out}_{\omega,t}$ | Grid import/export availability | ratio in $[0,1]$ |
| $I_{\omega,a,t}$ | Natural inflow to storage asset | MWh |
| $\Delta t$ | Interval duration | h |
| $\underline E_a,\overline E_a$ | Minimum and maximum stored energy | MWh |
| $E^{0}_a$ | Initial stored energy | MWh |
| $E^{term}_a$ | Minimum terminal stored energy | MWh |
| $\overline P^{ch}_a,\overline P^{dis}_a$ | Charge and discharge power limits | MW |
| $\eta^{ch}_a,\eta^{dis}_a$ | Charge and discharge efficiencies | ratio |
| $c^{ch}_a,c^{dis}_a$ | Variable storage operating costs | currency/MWh |
| $c^U$ | Unserved-energy penalty | currency/MWh |
| $c^S$ | Inflow-spillage penalty | currency/MWh |
| $v^E_a$ | Terminal value of stored energy in asset $a$ | currency/MWh |
| $p_\omega$ | Normalized scenario probability | ratio |

Each asset may define its own $v^E_a$. If it is omitted, the project-level `terminal_energy_value_per_mwh` is used as a backward-compatible default. This permits technology- and reservoir-specific opportunity values without changing existing project results.

### Decision variables

| Symbol | Meaning | Domain |
|---|---|---|
| $P^{ch}_{\omega,a,t}$ | Charging power | nonnegative continuous |
| $P^{dis}_{\omega,a,t}$ | Discharging power | nonnegative continuous |
| $E_{\omega,a,t}$ | Stored energy | nonnegative continuous |
| $z_{\omega,a,t}$ | Charging-mode indicator | binary |
| $G^{in}_{\omega,t}$ | Grid imports | nonnegative continuous |
| $G^{out}_{\omega,t}$ | Grid exports | nonnegative continuous |
| $U_{\omega,t}$ | Unserved energy | nonnegative continuous |
| $C_{\omega,t}$ | Renewable curtailment | nonnegative continuous |
| $S_{\omega,a,t}$ | Spilled natural inflow | nonnegative continuous |

The deterministic model is obtained by removing the scenario index.

## Deterministic portfolio formulation

### Objective function

The deterministic problem minimizes net system cost over the look-ahead horizon:

$$
\min \sum_{t\in\mathcal T}
\left[
\pi^{in}_tG^{in}_t
-\pi^{out}_tG^{out}_t
+c^U U_t
+\sum_{a\in\mathcal A}
\left(c^{ch}_aP^{ch}_{a,t}+c^{dis}_aP^{dis}_{a,t}\right)\Delta t
\right]
-\sum_{a\in\mathcal A}v^E_aE_{a,H}.
$$

The terminal-value term discourages artificial depletion at the end of a finite look-ahead window. Hard terminal minimums provide an additional feasibility requirement. These mechanisms have different meanings: a terminal minimum is a constraint, whereas terminal value represents the opportunity cost of energy remaining after the modeled horizon.

#### Calibration guidance

The terminal coefficient is a marginal continuation value in currency per MWh of stored energy at the planning boundary. It should represent the value expected after the modeled window, not the historical acquisition cost of the energy. Suitable evidence includes a longer-horizon model's terminal-state shadow values, historical marginal water values, or the avoided cost of future grid purchases. For a battery valued from an expected future discharge price, a first approximation is the future price multiplied by discharge efficiency, less marginal discharge and degradation costs. Reservoir values should also reflect downstream water use and seasonal scarcity when those effects lie outside the short-term model.

Calibration should use low, central, and high cases and compare resulting final states, dispatch, shortage, and terminal credit. Values should remain below implausible scarcity or unserved-energy penalties unless retained energy truly has that consequence; otherwise the model may hoard energy. Hard safety, contractual, or environmental requirements belong in `terminal_energy_minimum_mwh`, not in an inflated economic value. The current coefficient is linear and constant within a run, so it is a local approximation rather than a state-dependent value function.

### System energy balance

All storage assets participate in one balance:

$$
R_t-C_t+G^{in}_t+U_t
+\Delta t\sum_{a\in\mathcal A}P^{dis}_{a,t}
=D_t+G^{out}_t
+\Delta t\sum_{a\in\mathcal A}P^{ch}_{a,t}.
$$

The common balance couples the assets economically. The solver can assign a short, high-power event to a battery while preserving a reservoir for a longer event. Assets are not optimized separately because separate solutions would ignore their competition for low-price charging energy and high-value discharge opportunities.

### Asset state transition

For each asset and interval:

$$
E_{a,t+1}=E_{a,t}
+\eta^{ch}_aP^{ch}_{a,t}\Delta t
-\frac{P^{dis}_{a,t}\Delta t}{\eta^{dis}_a}.
$$

The deterministic optimizer currently has no natural-inflow term. Natural inflow is represented in the stochastic formulation and during closed-loop simulation.

### Operating limits

Each asset obeys:

$$
\underline E_a\le E_{a,t}\le\overline E_a,
$$

$$
P^{ch}_{a,t}\le\overline P^{ch}_a z_{a,t},
$$

$$
P^{dis}_{a,t}\le\overline P^{dis}_a(1-z_{a,t}),
$$

$$
E_{a,H}\ge E^{term}_a.
$$

The binary variable prevents a single asset from charging and discharging simultaneously. Different assets may legitimately operate in opposite directions in the same interval. Such portfolio behavior may arise from different terminal requirements, efficiencies, operating costs, inflows, or power limits.

Renewable curtailment is bounded by available renewable energy:

$$
0\le C_t\le R_t.
$$

When configured, grid-connection ratings and availability profiles impose

$$
G^{in}_{\omega,t}\le\overline G^{in}A^{in}_{\omega,t}\Delta t,
\qquad
G^{out}_{\omega,t}\le\overline G^{out}A^{out}_{\omega,t}\Delta t.
$$

The same bounds apply with base availability profiles and without the scenario index in deterministic mode. Scenario profiles override the base when supplied; otherwise they inherit it. Availability one means the connection is fully available, a value between zero and one represents a derating, and zero represents a complete outage. An omitted rating preserves backward-compatible unlimited exchange, and validation rejects nontrivial availability profiles without a corresponding rating. Input validation also requires the export price not to exceed the import price in the base data, which suppresses direct buy-and-resell arbitrage under the current price construction.

## Stochastic extensive-form formulation

### Scenario construction

Each scenario supplies complete time series for demand, renewable production, prices, and natural inflows. Demand, renewable production, and prices are produced by multiplying the corresponding base series by scenario-specific multipliers. Natural inflows can be specified separately for each storage asset. A legacy inflow series is assigned to the first asset when asset-specific data are absent; unspecified inflows for other assets are zero.

Provided scenario weights are normalized to sum to one. If a complete positive set of weights is not supplied, scenarios receive equal probabilities.

### Expected-cost objective

The stochastic model minimizes probability-weighted cost:

$$
\min \sum_{\omega\in\Omega}p_\omega Q_\omega,
$$

where $Q_\omega$ contains the same cost components as the deterministic objective, evaluated using scenario-specific decisions and data, plus the spillage cost

$$
c^S\sum_{a\in\mathcal A}\sum_{t\in\mathcal T}S_{\omega,a,t}.
$$

### Natural inflow and optimized spillage

For every scenario, asset, and interval, the stochastic storage transition is

$$
E_{\omega,a,t+1}=E_{\omega,a,t}
+\eta^{ch}_aP^{ch}_{\omega,a,t}\Delta t
-\frac{P^{dis}_{\omega,a,t}\Delta t}{\eta^{dis}_a}
+I_{\omega,a,t}-S_{\omega,a,t},
$$

with

$$
0\le S_{\omega,a,t}\le I_{\omega,a,t}.
$$

Spillage is scenario-dependent recourse: it is chosen after the corresponding inflow realization and is not constrained by the charge/discharge nonanticipativity window. The upper bound prevents the model from discarding previously stored energy under the label of spill. A configurable nonnegative penalty, `spill_penalty_per_mwh`, discourages avoidable spill and makes its economic effect explicit. Its default value is small (0.01 currency/MWh), so it primarily breaks ties without overstating the cost of unavoidable overflow.

The energy module currently optimizes expected cost only. It does not yet expose conditional value at risk, expected-shortfall constraints, or worst-case energy objectives analogous to the risk modes demonstrated by the prototype capacity-planning module.

### Nonanticipativity

Let $K$ be the configured commitment-window length. For every asset, pair of scenarios, and committed interval:

$$
P^{ch}_{\omega,a,t}=P^{ch}_{\omega',a,t},
\qquad
P^{dis}_{\omega,a,t}=P^{dis}_{\omega',a,t},
\qquad
z_{\omega,a,t}=z_{\omega',a,t},
\quad t<K.
$$

These equations ensure that near-term physical actions do not depend on information that has not yet been observed. After the commitment window, each scenario has independent recourse.

This structure should be interpreted carefully. It is an extensive-form model with a common near-term decision and scenario-dependent continuation. It is not a general multistage scenario tree. Once the commitment window ends, the mathematical formulation allows a scenario's decisions to use its entire remaining trajectory. Gradual information revelation is instead approximated operationally by resolving the model at the next real-time step.

## Rolling-horizon controller

The execution service turns the finite-horizon optimizer into a feedback controller. At operating time $\tau$, the observed state is the vector

$$
S_\tau=(E_{1,\tau},E_{2,\tau},\ldots,E_{|\mathcal A|,\tau}).
$$

The controller performs the following sequence:

1. Read the current stored energy of every asset.
2. Slice forecasts and scenarios to the configured look-ahead window.
3. Replace each asset's initial state with its observed state.
4. Solve the deterministic or stochastic portfolio MILP.
5. Retain only the first charge and discharge decision for each asset.
6. Observe realized demand, renewable production, prices, and inflows.
7. Apply physical limits, update each asset state, and record any adjustment or spill.
8. Advance one interval and repeat.

An intermediate window does not impose the original end-of-study terminal minimum prematurely. The preparation service replaces it with the asset's physical minimum until the rolling window reaches the end of the complete study. Asset-specific terminal values remain active at every look-ahead boundary because they approximate continuation value and prevent myopic depletion.

This process is model-predictive control. It creates feedback because every new optimization depends on the realized state, but it does not precompute a policy for every possible future state. The theoretical foundation and terminology follow the standard MPC framework described by Rawlings, Mayne, and Diehl.

## Closed-loop simulation

Closed-loop simulation evaluates deterministic and stochastic policies on the same realized scenario. At each interval, both policies receive their own resulting storage state but face identical realized demand, renewable production, prices, and inflows. This common-realization design prevents differences in exogenous conditions from being mistaken for differences in policy quality.

The simulation layer distinguishes proposed and applied actions. A discharge is clipped when it would violate the asset's minimum energy. Energy above maximum capacity after an inflow is recorded as spill. Grid imports and exports then close the system balance subject to the selected realized scenario's availability-adjusted capacities, falling back to the base profile when that scenario has no override. A deficit beyond import capacity becomes unserved energy and incurs the shortage penalty. When export capacity binds, renewable output is curtailed first; a remaining surplus caused by planned discharge is resolved by reducing discharge and retaining energy in storage, with additional inflow spill only when required by the storage maximum.

The optimizer and simulator use the same physical convention: realized natural inflow may be spilled, spill cannot exceed that interval's inflow, and spilled energy incurs the configured penalty. The optimizer chooses scenario-specific spill jointly with dispatch; the simulator records unavoidable overflow after applying the planned action. This alignment prevents artificial infeasibility when inflow exceeds available storage capacity and keeps policy cost comparisons consistent.

## Computational solution

The formulation is built with Pyomo and solved by HiGHS. Binary charging-mode variables make the deterministic and stochastic formulations mixed-integer linear programs.

For $A$ assets, $T$ intervals, and $W$ scenarios, the principal asset-indexed variable and constraint counts grow approximately in proportion to $A T$ in deterministic mode and $W A T$ in stochastic mode. Increasing the number of scenarios and the commitment window also adds nonanticipativity equations. The formulation therefore scales linearly in raw index count, although branch-and-bound effort for binary decisions can grow nonlinearly.

The solve sequence is:

```text
Validated project data
        ↓
Pyomo sets, variables, objective, and constraints
        ↓
HiGHS presolve and MILP branch-and-bound
        ↓
Termination classification
        ↓
Business-facing portfolio and per-asset results
        ↓
Independent residual validation
```

The result extractor reports both portfolio aggregates and asset-specific dispatch. Aggregate charge and discharge values are sums across assets; aggregate stored energy is the sum of asset states. Decisions should be audited at asset level whenever physical feasibility or technology behavior matters.

## Validation and reproducibility

The implementation independently recomputes:

- the system energy-balance residual;
- every asset's storage-transition residual;
- simultaneous charge and discharge for each asset;
- terminal-requirement margins;
- stochastic nonanticipativity residuals.
- spill upper-bound violations and spill-inclusive storage-transition residuals.

A result is marked validated only when the measured residuals fall within tolerance. Solver optimality and equation validation answer different questions: solver status describes the optimization algorithm's termination, while residual validation checks whether the interpreted solution respects the modeled physics.

Every asynchronous run stores a complete project and request snapshot. This makes the numerical input to a historical run reproducible even if the project is edited later. Reproducibility still depends on recording software and solver versions when studies are used for formal comparison; version metadata is a recommended addition.

The automated test suite covers single-asset compatibility, asset-specific terminal dispatch and accounting, multi-asset deterministic dispatch, stochastic nonanticipativity, asset-specific inflows, exact wet/dry spill accounting, spill-cost consistency in closed-loop simulation, rolling state replacement, closed-loop state continuity, Bayesian learning, coordinated two-asset state transitions, grid-exact and matched-information joint-DP comparisons, seeded validation reproducibility and export, posterior-rounding robustness, background API execution, and result validation.

## Current assumptions and limitations

The following assumptions define the interpretation of present results:

1. **Single electrical bus.** Storage location and transmission congestion are absent.
2. **Exogenous grid availability.** Import/export availability may vary by period and scenario, but outage probabilities and transitions are supplied by the study rather than estimated by the model.
3. **Perfect deterministic forecasts.** Deterministic runs know the selected base trajectory over the look-ahead window.
4. **Finite exogenous scenarios.** The stochastic model does not estimate or generate probability distributions.
5. **Two-stage-style recourse.** Scenario information is not revealed through a general multistage tree.
6. **Expected-cost risk preference.** Tail risk and robust objectives are absent from the energy module.
7. **No degradation or cycling limits.** Battery aging, cycle budgets, and state-dependent efficiency are absent.
8. **No self-discharge, ramping, or minimum operating duration.** Power can change freely between intervals within its static limit.
9. **No reserves or ancillary services.** Storage earns value only through the modeled energy balance and terminal energy.
10. **Linear terminal energy values.** Values may differ by asset but remain constant, scenario-independent marginal approximations rather than state-dependent continuation functions.
11. **Constant interval duration.** One $\Delta t$ applies throughout a study.
12. **Configured Gaussian observation errors.** The current energy likelihood and its width are synthetic study assumptions, not estimates from historical forecast residuals.
13. **Small centralized benchmark.** The matched-information DP is limited to two assets, a finite energy grid, and at most three informative observation channels per period; Gaussian expectations use quadrature.
14. **Controlled validation horizons.** Statistical sweeps cover three and six periods with two persistent scenarios. Twelve- and 24-period results use only three seeds. The longer cases repeat common low/high price opportunities and one early scenario signal, so they do not establish performance under seasonal dynamics, repeated information arrivals, or regime switching.

These are model boundaries, not implementation details. A study conclusion should not rely on a phenomenon that the formulation does not represent.

## Development roadmap

### Phase 1 operational baseline (frozen after milestone 4)

The first phase should improve the current MILP without changing its fundamental control architecture.

1. **Completed 25 November 2026:** add an asset-specific stochastic spill variable, spill penalty, residual validation, scenario/asset reporting, simulation cost alignment, UI interpretation, and analytical regression tests.
2. **Completed 25 November 2026:** add optional fixed grid import/export capacities, outage representation through zero capacity, optimizer/simulator consistency, shortage and curtailment accounting, capacity diagnostics, UI interpretation, and analytical regression tests.
3. **Completed 3 December 2026:** add base and scenario-specific grid availability profiles, partial deratings, complete outages, rolling-window slicing, realized-path enforcement, outage reporting, UI interpretation, and analytical regression tests.
4. **Completed 3 December 2026:** add asset-specific terminal energy values, legacy project-level fallback, deterministic and stochastic objective integration, rolling-horizon and simulation alignment, per-asset result reporting, UI interpretation, calibration guidance, and analytical regression tests.
5. **Deferred:** self-discharge, charge and discharge availability, and optional ramp limits.
6. **Deferred:** battery degradation costs, throughput accounting, and cycle constraints.
7. **Deferred:** reserve products and headroom constraints.
8. **Deferred:** energy risk modes such as conditional value at risk and worst-case scenario cost.
9. **Deferred:** expanded run-version metadata.

The baseline is intentionally frozen to keep the operational formulations auditable while the project pursues dynamic programming. Deferred mechanisms should be activated only by a named study requirement.

Completion criteria should include equations in this document, schema validation, result fields, independent residual checks, deterministic and stochastic unit tests, API tests, and a reproducible numerical example for every new physical mechanism.

### Phase 2 Bayesian DADP controller

The active research direction combines the thesis architecture—finite persistent scenarios with online Bayesian probability updates—with dual approximate dynamic programming. Asset-level value functions depend only on local stored energy and are coordinated through a deterministic price process. A global short-horizon MILP restores the shared energy balance and binary operating details.

**Implemented 11 December 2026 as an experimental baseline and corrected 15 December 2026:** scenario-specific univariate asset value functions, Gaussian-likelihood Bayesian updates, posterior-weighted branch costs, common nonanticipative storage actions, scenario-specific grid recourse and next states, piecewise-linear continuation values, one-period coordinated MILP dispatch, API selection, closed-loop belief traces, UI comparison, and analytical regression tests. Bayesian probabilities weight scenario cost evaluations; uncertain inputs are not averaged before optimization. The Gaussian likelihood is an energy-specific continuous-error assumption; the thesis uses the same recursive Bayesian architecture with a Poisson likelihood for integer patient arrivals.

The first controlled two-asset experiment uses heterogeneous reservoir and battery efficiencies and an early observation that identifies a later stress price. On the same realized path, Bayesian DADP updates the stress posterior from 0.05 to 1.0 and reduces realized cost from EUR 1,500.00 for both deterministic and fixed-prior stochastic policies to EUR 772.22. Both assets charge and later discharge while their individual state equations remain satisfied.

A centralized two-asset dynamic program now supplies a grid-exact benchmark with joint state $(E_1,E_2,\pi)$, exhaustive joint actions, and deterministic Bayesian observation partitions. On its 9 by 9 energy grid, Bayesian DADP matches the exact policy on both the normal path (EUR 440.00) and uncongested stress path (EUR 772.22). A companion case reduces future demand below combined storage capability. The original grid-price baseline costs EUR 588.42 against the joint DP's EUR 467.22. After 80 projected dual iterations and ergodic primal recovery, DADP also costs EUR 467.22; its EUR 467.03 lower bound leaves a EUR 0.20 (0.04%) certificate gap.

**Validation milestone expanded and rerun 16 December 2026:** the seeded research harness varies demand/capacity ratio, asset efficiency, grid congestion, stress probability and price, and observation noise. It compares deterministic-observation and matched-information Gaussian-quadrature joint DP, coordinated and optionally uncoordinated DADP, and optional rolling controls on common paths; exports JSON/CSV; and reports cost tails, physical and coordination residuals, runtime, stratum summaries, true-scenario posterior probability, Brier score, and log loss. The measurement generator and Gaussian likelihood share a common base-forecast error scale; deliberate likelihood misspecification remains a separate flag. Against the matched-information reference, seeds 0-99 give 0.48% overall p95 and noise-stratum p95 values of 0.085%, 0.49%, and 0.71%. Untouched seeds 100-199 give 0.54% overall p95 and stratum values of 0.30%, 0.50%, and 0.90%. Both samples assign about 97.3% mean posterior probability to the realized scenario with mean Brier score about 0.036 and maximum residual 1.78e-15 MWh. A separate 9/17/25 audit limits the last expected-cost energy-grid change to 0.39% across three representative grid regimes; a three-to-five-node quadrature audit changes expected benchmark cost by at most 0.16% on three noisy representatives. The experimental algorithm, command, and limitations are specified in [`bayesian-dadp-design.md`](bayesian-dadp-design.md).

**Longer-horizon milestone implemented and run 16 December 2026:** the harness now accepts a configurable horizon. Cases above three periods preserve the early Bayesian signal, move the stress event to the final period, and insert alternating shared low/high prices to force repeated storage cycling without adding scenario information. On six-period seeds 0-29, median excess cost is 0%, p95 is 0.97%, and maximum physical residual is 8.88e-15 MWh. Untouched seeds 100-129 give 0% median, 0.10% p95, and 3.55e-15 MWh maximum residual. Three-seed 12- and 24-period scaling checks give p95 values of 0.47% and 0.24%. At 24 periods, mean noisy joint-DP training time is 34.5 seconds per case versus 2.1 seconds for DADP. The longer smoke tests do not replace broader full-day sampling.

**Heterogeneous-portfolio milestone implemented and run 16 December 2026:** the exact-observation joint DP is now asset-generic for tiny research cases, while the production two-asset benchmark interfaces remain backward compatible. A three-asset, three-period, 3 by 3 by 3 grid check confirms one centralized action per asset and 27 joint energy states; its coarse discrete objective is not compared directly with continuous DADP. On six-period seeds 0-2, DADP is physically feasible for 3, 5, and 10 heterogeneous assets and has lower mean expected cost than deterministic and stochastic rolling controls at each size. Mean training time is 1.15, 1.44, and 3.12 seconds; maximum physical residual is 1.30e-14 MWh. Expected cost-to-dual-bound gaps are 15.2%, 16.2%, and 19.4%, so the experiment establishes feasible scaling and competitive control but not near-optimality.

**Limited-lookahead comparison implemented and run 16 December 2026:** the scaling harness now supports a rolling-lookahead setting and a Bayesian stochastic-rolling comparator that consumes the same noisy observations and likelihood as DADP. On a 24-period horizon with six-period rolling lookahead, DADP is 0.80%, 0.96%, and 1.13% cheaper than fixed-prior stochastic rolling for 3, 5, and 10 assets. Compared with Bayesian stochastic rolling, however, DADP differs by only -0.028%, +0.038%, and -0.068%. Bayesian learning therefore explains almost all measured improvement; DADP continuation values add no material economic advantage in this sample. DADP is also slower: online solver time is roughly twice Bayesian rolling, in addition to offline training. The next comparison must introduce long-duration scarcity, delayed inflows, or terminal value outside the six-period window rather than merely extending repeated short storage cycles.

**Long-duration scarcity milestone implemented and run 17 December 2026:** a 48-period case combines a slow 36 MWh reservoir, a 12 MWh medium-duration store, a 6 MWh battery, gradual noisy scenario signals, and a 12-period grid derating beginning at period 36. A six-period rolling controller first sees the derating at period 31. The experiment exposed a local-DP discretization error for assets whose one-period reachable energy movement was smaller than a global energy-grid step; transitions now add the exact reachable endpoints and have regression coverage. Across observation seeds 0-2, DADP stores 24.66 MWh on average before visibility on stress paths, eliminates expected shortage to numerical tolerance, and costs EUR 8,748.58 versus EUR 16,467.80 for Bayesian stochastic rolling—a 46.87% reduction. Both policies use identical observations and converge to about 99.998% mean probability on the realized scenario, so the improvement is attributable to continuation value rather than information. DADP trains in 9.25 seconds on average and its stress-path finite-grid dual gap averages 2.90%.

**Replicated robustness sweep completed 18 December 2026:** the long-duration generator exposes scarcity severity and duration, stress prior, signal strength, observation noise, and reservoir size and power. The pre-registered gate requires at least 5% median saving, no seed more than 1% worse than Bayesian rolling, no additional expected shortage, physical residual at most 1e-8 MWh, and finite-grid dual gap at most 5%. Across seeds 0-9, milder scarcity produces 28.20% mean saving (95% Student-t interval 27.89-28.51%; worst seed 27.58%), a 10% stress prior produces 22.52% (22.00-23.04%; worst 21.26%), and a weaker signal with doubled noise produces 46.21% (46.2071-46.2078%; worst 46.2067%). DADP eliminates 3.55, 2.62, and 8.10 MWh of mean expected shortage, respectively. Maximum physical residual is 2.93e-15 MWh and maximum finite-grid dual gaps are 0.43%, 0.29%, and 2.96%. All conditions pass. Seed-level atomic checkpoints and signature-validated resume are implemented.

**Twelve-period rolling-lookahead boundary completed 18 December 2026:** on seeds 0-2, DADP costs EUR 8,748.58 versus EUR 13,557.71 for Bayesian rolling, a mean saving of 35.43% (95% Student-t interval 30.23-40.62%; worst seed 33.01%). Bayesian rolling expected shortage improves from 8.02 MWh with six-period lookahead to 5.00 MWh with 12-period lookahead, while DADP remains at numerical zero. Mean online time is 2.20 seconds per path for DADP and 3.47 seconds for rolling, plus 6.94 seconds of offline DADP training. Maximum physical residual is 8.88e-16 MWh and maximum finite-grid dual gap is 0.88%; every gate passes. The earlier stopped combined batch reflected total serial experiment cost, not pathological runtime in this comparator. The boundary shows that a longer rolling window narrows, but does not eliminate, the benefit of pre-positioning a slow reservoir.

**Long-duration portfolio scaling completed 18 December 2026:** the scarcity generator now splits the three storage archetypes across 5 and 10 assets while scaling aggregate demand, grid capacity, storage energy, and storage power by the same factor. Across seeds 0-2, DADP costs EUR 14,635.61 versus EUR 27,576.22 at 5 assets (46.93% saving) and EUR 29,499.71 versus EUR 55,022.50 at 10 assets (46.39% saving). Expected shortage is 0.056 versus 13.50 MWh and 0.35 versus 26.87 MWh, respectively. Mean finite-grid dual gaps are 1.25% and 2.03%, maximum physical residual is 3.55e-15 MWh, and all 72 backend tests pass. Mean offline training grows from 10.11 to 23.54 seconds and DADP online time from 2.98 to 5.79 seconds per path. This establishes controlled mechanism persistence through 10 assets, not arbitrary-size scalability or exact optimality.

**Heterogeneous portfolio robustness completed 18 December 2026:** individual asset sizes, efficiencies, and variable costs now vary within each archetype while aggregate storage energy and power remain fixed. Signature-validated atomic checkpoints support per-case resume, and a final resume-only pass verified all 20 seed/size cases. Across seeds 0-9, mean DADP savings are 42.40% at 5 assets and 43.04% at 10; worst-seed savings are 39.61% and 40.66%. Expected shortage falls from 12.83 to 0.97 MWh and from 25.80 to 1.61 MWh, with maximum physical residual 3.55e-15 MWh. The result is a partial pass: mean finite-grid dual gaps rise to 7.23% and 6.31%, and maximum pathwise gaps reach 41.60% and 39.85%, violating the 5% certificate gate. The policy advantage and feasibility persist, but the current lower bound is not strong enough to claim near-optimality for heterogeneous portfolios. Parallel-worker runtime figures are excluded. All 73 backend tests pass.

**Adaptive-cut holdout completed 29 December 2026:** after refinement using seeds 0-9, the opt-in adaptive variant passed a 5% probability-weighted cost-to-dual-bound gap criterion on all 20 heterogeneous 5/10-asset cases on seeds 200-209. Mean gaps were 2.50% and 1.74%, with a worst case of 4.71%. This is a controlled synthetic holdout and its expected-gap criterion differs from the earlier pathwise criterion. Experimental recourse-solver reuse reduced online wall time but caused one of six screened cases to exceed 5%, so it remains opt-in. The [DADP design](bayesian-dadp-design.md#portfolio-scarcity-cuts) records the data and limitations.

### Deferred benchmark: multistage scenario tree

A true multistage extensive form should represent a filtration of information. Scenarios that share the same observed history must share decisions at the corresponding node. If $h_t(\omega)$ denotes the information history of scenario $\omega$ through stage $t$, then

$$
h_t(\omega)=h_t(\omega')
\Longrightarrow
u_{\omega,t}=u_{\omega',t}.
$$

Implementation requires explicit scenario-tree nodes, parent-child relationships, conditional probabilities, node-indexed decisions, and history-based nonanticipativity. A small tree should be introduced first and compared against the current commitment-window approximation. Tree reduction or recombination will be necessary for longer horizons.

### Alternative benchmark: centralized dynamic value functions

A full stochastic dynamic program uses the Bellman recursion

$$
V_t(S_t,X_t)=\min_{u_t\in\mathcal U(S_t,X_t)}
\left\{c_t(S_t,X_t,u_t)
+\mathbb E\left[V_{t+1}(S_{t+1},X_{t+1})\mid S_t,X_t\right]\right\},
$$

where $S_t$ is the vector of asset energy states and $X_t$ contains observable exogenous information. Direct state discretization becomes impractical as the number of assets grows because the number of joint states increases exponentially.

Stochastic dual dynamic programming avoids explicit state-grid enumeration by approximating convex future-cost functions with piecewise-linear cuts:

$$
\widehat V_t(S_t)=\max_{k\in\mathcal K_t}
\left\{\alpha_{t,k}+\sum_{a\in\mathcal A}\beta_{t,k,a}E_{a,t}\right\}.
$$

The coefficients $\beta_{t,k,a}$ provide state- and stage-dependent marginal storage values. This approach was introduced for multistage energy planning by Pereira and Pinto and remains particularly relevant to multi-reservoir systems.

Standard SDDP relies on convex stage problems. The current binary charging-mode variables violate that condition. The first hybrid implementation therefore derives supporting cuts from a continuous portfolio recourse relaxation while retaining binary charge/discharge logic in the online MILP. A full iterative implementation should still evaluate three alternatives:

- remove the binaries when price ordering, positive losses, and operating costs are sufficient to rule out simultaneous operation;
- use a method designed for integer multistage decisions, with explicit computational benchmarks;
- adopt a hybrid design in which SDDP calculates long-term continuation values and the current short-term MILP retains detailed binary operation.

The hybrid design remains an experimental research direction. It preserves auditable short-term constraints while augmenting asset-specific DADP values with a coupled approximation of future opportunity cost. Independent calibration and holdout sweeps against a centralized controller with the same noisy information support the approach on controlled cases. The 24-period repeated-cycle comparison shows Bayesian rolling is equivalent and faster when important opportunity costs fit inside six periods. Longer scarcity cases show the value of earlier preparation, and the adaptive-cut holdout meets the probability-weighted 5% gap criterion across 20 heterogeneous cases. These results do not establish a pathwise guarantee or performance on historical data. The next step is historical-data evaluation at 15-minute resolution, including negative prices and likelihood estimation from forecast errors.

### Phase 4 network and market representation

When asset location becomes decision-relevant, the common balance should be replaced by nodal balances. The extended model would require buses, transmission links, directional capacity, losses or a linearized power-flow representation, nodal demand and renewable generation, and storage-to-bus assignments. Grid outages and congestion could then affect each asset differently.

This phase should follow, rather than precede, basic grid-capacity limits and calibrated uncertainty. Network detail adds little value if the underlying operational and stochastic assumptions remain incomplete.

## Upgrade decision framework

Every proposed extension should answer five questions before implementation:

| Question | Required evidence |
|---|---|
| What decision will change? | A named operational or planning decision exposed by the API |
| What physical or economic mechanism is missing? | An equation, constraint, cost term, or information structure |
| What data are required? | Units, time resolution, validation rules, and uncertainty source |
| How will correctness be tested? | Analytical case, residual check, regression test, and acceptance tolerance |
| What is the computational impact? | Variable and constraint growth, solve-time benchmark, and fallback behavior |

An extension should not be considered complete when it only changes the optimizer. It must also update schemas, rolling-horizon state handling, simulation, result extraction, diagnostics, tests, user-interface interpretation, and this model reference.

## Document maintenance protocol

This file is the scientific contract for the energy module. Any change to the formulation or information structure should update it in the same change set as the code.

For each upgrade:

1. Update the baseline date and model scope.
2. Add or revise the governing equation.
3. State the new assumption and its units.
4. Identify deterministic, stochastic, rolling-horizon, and simulation effects.
5. Add validation logic and tests.
6. Record the change in the evolution table below.

| Date | Model version | Change | Validation evidence |
|---|---|---|---|
| 2026-11-24 | Multi-asset baseline | Replaced the single storage asset with a portfolio indexed by asset; added per-asset state, limits, costs, inflows, rolling state, simulation trace, and scenario commitments | Backend test suite and frontend production build |
| 2026-11-25 | Optimized spillage | Added bounded scenario- and asset-indexed spillage to the stochastic state transition and objective; aligned result extraction, simulation costs, UI reporting, and diagnostics | Analytical wet/dry regression tests, full backend suite, frontend production build, regenerated PDF |
| 2026-11-25 | Fixed grid connection | Added optional import/export ratings to deterministic and stochastic dispatch; aligned closed-loop shortage, curtailment, cost, UI, and residual diagnostics | Binding import/export, half-hour scaling, stochastic capacity, and complete-outage regression tests |
| 2026-12-03 | Grid availability profiles | Added base and scenario-specific import/export availability, deratings and outages; aligned rolling horizons, realized simulation, diagnostics, and UI reporting | Deterministic derating, scenario outage, validation, rolling-slice, full backend suite, and frontend production build |
| 2026-12-03 | Asset-specific terminal values | Added per-storage continuation values with project-level fallback; aligned deterministic/stochastic objectives, simulation accounting, diagnostics, UI reporting, and calibration guidance | Analytical allocation, compatibility, stochastic scenario, simulation accounting, full backend suite, and frontend production build |
| 2026-12-11 | Experimental Bayesian DADP | Added finite-scenario Bayesian learning, scenario/asset value tables, projected dual-price improvement, ergodic primal recovery, posterior-weighted continuation values and targets, coordinated online MILP dispatch, dual diagnostics, closed-loop belief traces, API/UI selection, and an explicit research boundary | Bayesian discrimination, future-value transfer, closed-loop belief-update, two-asset economic/state-balance experiment, 9 by 9 grid-exact joint-DP sanity and asset-competition comparisons, EUR 0.20 dual certificate gap, and API regression tests; 54-test backend suite; frontend production build |
| 2026-12-15 | Bayesian DADP validation and branch correction | Added seeded parameter generation, matched-path joint-DP/DADP/rolling comparisons, observation-noise injection, JSON/CSV export, confidence intervals, tail gaps, residuals, dual diagnostics, runtime reporting, and an executable acceptance gate; replaced posterior-mean online inputs with posterior-weighted scenario costs, common storage actions, scenario recourse, and piecewise continuation curves | The corrected sweep isolated a binding-grid scarcity error in the separable continuation approximation |
| 2026-12-15 | Portfolio scarcity cuts | Added stage-lazy supporting cuts from continuous portfolio recourse relaxations, sampled low-energy, asset-axis, recovered-target, capacity-edge, and full-energy states; retained the binary online MILP and Bayesian scenario weighting | 59 backend tests, binding-grid regression, and frontend build; six-seed noiseless median and 95th-percentile excess both 0%, all-path 95th percentile 8.04%, physical residual below tolerance |
| 2026-12-16 | Expanded validation and benchmark convergence | Added 100-seed CLI ranges, optional control-policy skipping, stratum summaries, a separate finite-grid convergence report, and coverage for unlimited-grid generated cases | 100 cases/200 paths; noiseless median 0%, noiseless 95th percentile 0.46%, all-path 95th percentile 3.17%, maximum residual 1.78e-15 MWh; 17-to-25 grid change at most 0.39% on three representatives |
| 2026-12-16 | Bayesian likelihood calibration | Matched Gaussian likelihood variance to the common base-forecast measurement model, added calibrated and deliberately misspecified validation modes, and reported true-scenario probability, Brier score, and log loss | Seeds 0-99: overall p95 0.74%, noiseless p95 0.085%; untouched seeds 100-199: overall p95 0.77%, noiseless p95 0.30%; both mean true-scenario posterior about 97.3% and Brier score about 0.036 |
| 2026-12-16 | Matched-information noisy benchmark | Added a centralized two-asset DP that integrates informative Gaussian measurements with Gauss-Hermite quadrature, uses the production Bayesian update, and consumes the same realized observation vectors as DADP | Seeds 0-99: overall p95 0.48%, 10%-noise p95 0.71%; untouched seeds 100-199: overall p95 0.54%, 10%-noise p95 0.90%; three-to-five-node expected-cost change at most 0.16% on three representatives; 62 backend tests |
| 2026-12-16 | Longer-horizon cycling validation | Parameterized the research horizon, moved terminal stress accordingly, added repeated shared low/high price opportunities, horizon strata, CLI control, and regression coverage | Six-period seeds 0-29: median 0%, p95 0.97%; untouched seeds 100-129: median 0%, p95 0.10%; three-seed 12/24-period p95 0.47%/0.24%; 63 backend tests |
| 2026-12-16 | Heterogeneous portfolio scaling | Generalized the exact-observation joint DP to tiny asset portfolios; added reproducible 3/5/10-asset generation, scaling CLI, rolling-control comparisons, dual-bound gaps, runtime and physical diagnostics | Three-asset 27-state structural sanity; six-period seeds 0-2 feasible through 10 assets; DADP below both rolling controls at each size; 1.30e-14 MWh maximum residual; 15.2-19.4% dual gaps; 65 backend tests |
| 2026-12-16 | Limited-lookahead Bayesian rolling comparison | Added configurable rolling lookahead and a stochastic rolling comparator using the same Bayesian observations, likelihood and posterior sequence as DADP | 24 periods, six-period lookahead, seeds 0-2: DADP within 0.07% of Bayesian rolling for 3/5/10 assets and slower online; Bayesian updating, not DADP continuation, explains almost all improvement over fixed-prior rolling; 65 backend tests |
| 2026-12-17 | Long-duration scarcity validation | Added a 48-period three-asset scarcity design, pre-visibility energy and expected-shortage diagnostics, and exact reachable endpoints when an asset's hourly movement is smaller than one energy-grid step | Seeds 0-2: DADP EUR 8,748.58 versus Bayesian rolling EUR 16,467.80; 46.87% reduction; expected shortage approximately zero versus 8.02 MWh; stress-path pre-visibility energy 24.66 MWh; 67 backend tests |
| 2026-12-18 | Long-duration robustness sweep | Parameterized scarcity, Bayesian information, and reservoir assumptions; added pre-registered aggregate gates, Student-t confidence intervals, worst-seed and runtime metrics, seed-level atomic checkpoints, signature-validated resume, focused experiment selection, and JSON/CSV export | Seeds 0-9: mean savings 28.20% under milder scarcity, 22.52% under a 10% stress prior, and 46.21% with weaker signals and doubled noise; every gate passes and expected shortage is eliminated |
| 2026-12-18 | Twelve-period rolling boundary | Doubled Bayesian rolling lookahead on the maintained 48-period scarcity case and retained matched observations, beliefs, and acceptance gates | Seeds 0-2: DADP saves 35.43% (95% interval 30.23-40.62%; worst seed 33.01%); rolling shortage improves to 5.00 MWh but remains above DADP's numerical zero; every gate passes |
| 2026-12-18 | Long-duration portfolio scaling | Added ratio-preserving 5/10-asset variants of the maintained scarcity case and a CLI option to omit irrelevant fixed-prior rolling baselines | Seeds 0-2: DADP saves 46.93% at 5 assets and 46.39% at 10 assets; expected shortage is 0.056/0.35 MWh versus rolling's 13.50/26.87 MWh; dual gaps are 1.25%/2.03%; 72 backend tests |
| 2026-12-18 | Heterogeneous portfolio robustness | Added centered within-archetype size, efficiency, and cost variation; atomic per-case checkpoint/resume; report reconstruction and aggregation | Seeds 0-9: mean savings 42.40%/43.04% and worst savings 39.61%/40.66% for 5/10 assets; shortage falls sharply and feasibility passes, but maximum pathwise dual gaps 41.60%/39.85% fail the 5% certificate; 73 backend tests |

## Implementation map

| Concern | Implementation |
|---|---|
| Data contract and result schemas | [`backend/app/modules/energy_storage/schemas.py`](../backend/app/modules/energy_storage/schemas.py) |
| Deterministic model composition | [`backend/app/modules/energy_storage/optimization/model.py`](../backend/app/modules/energy_storage/optimization/model.py) |
| Deterministic objective | [`backend/app/modules/energy_storage/optimization/objective.py`](../backend/app/modules/energy_storage/optimization/objective.py) |
| Deterministic constraints | [`backend/app/modules/energy_storage/optimization/constraints/`](../backend/app/modules/energy_storage/optimization/constraints/) |
| Stochastic model composition | [`backend/app/modules/energy_storage/optimization/stochastic/model.py`](../backend/app/modules/energy_storage/optimization/stochastic/model.py) |
| Stochastic constraints and nonanticipativity | [`backend/app/modules/energy_storage/optimization/stochastic/constraints.py`](../backend/app/modules/energy_storage/optimization/stochastic/constraints.py) |
| Bayesian DADP policy and value approximation | [`backend/app/modules/energy_storage/optimization/dadp/`](../backend/app/modules/energy_storage/optimization/dadp/) |
| Centralized exact and noisy-information benchmarks | [`backend/app/modules/energy_storage/optimization/benchmarks/`](../backend/app/modules/energy_storage/optimization/benchmarks/) |
| Portfolio scaling harness and CLI | [`backend/app/modules/energy_storage/optimization/benchmarks/portfolio_scaling.py`](../backend/app/modules/energy_storage/optimization/benchmarks/portfolio_scaling.py) |
| Rolling-horizon preparation | [`backend/app/modules/energy_storage/services/runs.py`](../backend/app/modules/energy_storage/services/runs.py) |
| Closed-loop simulation | [`backend/app/modules/energy_storage/services/simulation.py`](../backend/app/modules/energy_storage/services/simulation.py) |
| Mathematical contract summary | [`backend/app/modules/energy_storage/MODEL.md`](../backend/app/modules/energy_storage/MODEL.md) |
| Regression tests | [`backend/tests/energy_storage/test_energy_storage.py`](../backend/tests/energy_storage/test_energy_storage.py) |

## Scientific references

1. J. B. Rawlings, D. Q. Mayne, and M. M. Diehl, *Model Predictive Control: Theory, Computation, and Design*, 2nd ed., Nob Hill Publishing, 2020. [Author-maintained publication page](https://sites.engineering.ucsb.edu/~jbraw/mpc/index.html).
2. M. V. F. Pereira and L. M. V. G. Pinto, “Multi-stage stochastic optimization applied to energy planning,” *Mathematical Programming*, vol. 52, pp. 359–375, 1991. [https://doi.org/10.1007/BF01582895](https://doi.org/10.1007/BF01582895).
3. A. B. Philpott and Z. Guan, “On the convergence of stochastic dual dynamic programming and related methods,” *Operations Research Letters*, vol. 36, no. 4, pp. 450–455, 2008. [https://doi.org/10.1016/j.orl.2008.01.013](https://doi.org/10.1016/j.orl.2008.01.013).
4. C. Füllner and S. Rebennack, “Stochastic Dual Dynamic Programming and Its Variants: A Review,” *SIAM Review*, vol. 67, no. 3, pp. 415–539, 2025. [https://doi.org/10.1137/23M1575093](https://doi.org/10.1137/23M1575093).
