# Multi-Asset Energy-Storage Dispatch Model

This document is the mathematical contract for the first energy module. Code names match the formulation names so that future modifications can be reviewed equation by equation.

## Scope and assumptions

- A portfolio of pumped-hydro, battery, or generic storage assets connected to the same system balance.
- Perfect forecasts over a finite horizon.
- Constant interval duration `Δt` in hours.
- Linear charging and discharging efficiencies.
- Charging and discharging are mutually exclusive.
- Grid export price cannot exceed grid import price in this version.
- Grid import and export capacities are optional connection ratings with base and scenario-specific availability profiles; omitted capacities preserve unlimited exchange.
- Every asset has independent energy bounds, power limits, efficiencies, variable costs, initial state, terminal requirement, and terminal opportunity value.
- The deterministic model has no natural inflow; asset-specific scenario inflows are represented in the stochastic model and simulation.
- Reserves and ramping are future extensions.

## Sets

- `A`: storage assets.
- `T = {0, ..., H-1}`: dispatch periods.
- `T⁺ = {0, ..., H}`: storage-state boundaries.

All physical storage variables and constraints below are applied for every `a ∈ A`. The system energy balance uses the sum of charging and discharging across the portfolio; state transitions, bounds, efficiencies, costs, and terminal requirements remain asset-specific.

## Input parameters

`grid_import_capacity_mw` and `grid_export_capacity_mw` are optional connection ratings in MW. `grid_import_availability[t]` and `grid_export_availability[t]` are factors between zero and one. A scenario may override either base profile; an empty scenario profile inherits the base. A `null` capacity means unlimited exchange for backward compatibility and requires its base availability to remain one.

| Mathematical name | Code field | Unit | Meaning |
|---|---|---|---|
| `D_t` | `demand_mwh[t]` | MWh | Energy demand during period `t` |
| `R_t` | `renewable_generation_mwh[t]` | MWh | Available renewable energy |
| `πᶦ_t` | `grid_import_price_per_mwh[t]` | currency/MWh | Import price |
| `πᵉ_t` | `grid_export_price_per_mwh[t]` | currency/MWh | Export revenue rate |
| `Ē` | `energy_capacity_mwh` | MWh | Maximum stored energy |
| `E̲` | `minimum_energy_mwh` | MWh | Minimum stored energy |
| `E₀` | `initial_energy_mwh` | MWh | Initial stored energy |
| `Eᴴ_min` | `terminal_energy_minimum_mwh` | MWh | Required final energy |
| `vᴴ_a` | asset `terminal_energy_value_per_mwh` | currency/MWh | Marginal value of energy remaining at the horizon |
| `P̄ᶜ`, `P̄ᵈ` | maximum charge/discharge power | MW | Pump and turbine limits |
| `ηᶜ`, `ηᵈ` | charge/discharge efficiency | ratio | Conversion efficiencies |
| `cˢ` | `spill_penalty_per_mwh` | currency/MWh | Penalty for spilled natural inflow |

## Decision variables

| Mathematical name | Pyomo name | Unit |
|---|---|---|
| `Pᶜ_t` | `charge_power_mw[t]` | MW |
| `Pᵈ_t` | `discharge_power_mw[t]` | MW |
| `E_t` | `stored_energy_mwh[t]` | MWh |
| `Gᶦ_t` | `grid_import_mwh[t]` | MWh |
| `Gᵉ_t` | `grid_export_mwh[t]` | MWh |
| `U_t` | `unserved_energy_mwh[t]` | MWh |
| `C_t` | `renewable_curtailment_mwh[t]` | MWh |
| `z_t` | `is_charging[t]` | binary |

## Objective

Minimize total system cost:

```text
Σt [πᶦ_t Gᶦ_t - πᵉ_t Gᵉ_t
    + Σa (cᶜ_a Pᶜ_{a,t} + cᵈ_a Pᵈ_{a,t}) Δt
    + cᵘ U_t]
- Σa vᴴ_a E_{a,H}
```

Every term is a named Pyomo `Expression` in `optimization/objective.py` and is returned separately in the API result. An asset value overrides `EnergyProject.terminal_energy_value_per_mwh`; a null asset value inherits that project-level default so existing project payloads retain their original behavior. Results report both the portfolio terminal credit and its per-storage decomposition.

## Constraints

### Energy balance

For every period `t`:

```text
R_t - C_t + Gᶦ_t + Pᵈ_t Δt + U_t
= D_t + Pᶜ_t Δt + Gᵉ_t
```

Implemented as `model.energy_balance`.

### Storage transition

```text
E_{t+1} = E_t + ηᶜ Pᶜ_t Δt - Pᵈ_t Δt / ηᵈ
```

Implemented as `model.storage_transition`, with `model.initial_storage` fixing `E₀`.

### Storage limits

```text
E̲ ≤ E_t ≤ Ē
```

Implemented as `model.storage_minimum` and `model.storage_maximum`.

### Pump and turbine limits

```text
Pᶜ_t ≤ P̄ᶜ z_t
Pᵈ_t ≤ P̄ᵈ (1-z_t)
```

Implemented as `model.charge_power_limit` and `model.discharge_power_limit`. The binary variable prevents simultaneous pumping and generation.

### Terminal requirement

```text
E_H ≥ Eᴴ_min
```

Implemented as `model.terminal_storage_requirement`. This prevents the finite-horizon optimizer from creating an unrealistic benefit by emptying storage at the end.

### Renewable curtailment

```text
0 ≤ C_t ≤ R_t
```

Implemented as `model.renewable_curtailment_limit`.

### Grid connection limits

When a capacity is configured, grid exchange is bounded by its rating, interval availability, and interval duration:

```text
grid_import_mwh[t] <= grid_import_capacity_mw * grid_import_availability[t] * interval_hours
grid_export_mwh[t] <= grid_export_capacity_mw * grid_export_availability[t] * interval_hours
```

Implemented as `model.grid_import_limit` and `model.grid_export_limit` in both deterministic and stochastic formulations. Availability zero represents a complete outage and a value between zero and one represents a derating. Stochastic scenarios may carry different outage paths. Rolling-horizon preparation slices both base and scenario profiles to the active look-ahead window.

## Solution validation

`optimization/validation.py` independently recomputes energy balances, storage transitions, simultaneous operation, terminal compliance, and availability-adjusted grid-capacity violations from the returned values. Diagnostics also report binding periods, outage periods, and maximum connection utilization. A result is exposed as validated only when all residuals are within tolerance.

## Scenario-based extension

The stochastic model is implemented separately under `optimization/stochastic/`. It introduces a scenario set `Ω`, scenario probabilities `pω`, and scenario-indexed dispatch and storage variables.

The objective minimizes probability-weighted system cost:

```text
min Σω pω Costω
```

Demand, renewable production, prices, and natural inflows may differ by scenario.

For asset-specific inflow `I_{ω,a,t}`, optimized spill `S_{ω,a,t}` enters the state transition as:

```text
E_{ω,a,t+1} = E_{ω,a,t} + ηᶜ Pᶜ_{ω,a,t} Δt
              - Pᵈ_{ω,a,t} Δt / ηᵈ + I_{ω,a,t} - S_{ω,a,t}
0 ≤ S_{ω,a,t} ≤ I_{ω,a,t}
```

Scenario cost includes `cˢ S_{ω,a,t}`. Spill is scenario-dependent recourse and is not shared by the nonanticipativity constraints.

The physical charging and discharging actions in the configured commitment window are made before uncertainty is revealed:

```text
Pᶜ_{ω,t} = Pᶜ_{ω₀,t}
Pᵈ_{ω,t} = Pᵈ_{ω₀,t}       for t in the commitment window
z_{ω,t}  = z_{ω₀,t}
```

These equations are imposed separately for every storage asset and implemented as `model.nonanticipativity`. Grid balancing and decisions after the commitment window are scenario-dependent recourse decisions. The model is therefore one stochastic extensive-form optimization, not a collection of independently optimized scenarios.

## Rolling-horizon execution

At a new decision epoch, the API accepts the current absolute period, observed stored energy, and look-ahead length. It then:

1. Replaces the original initial storage with the observed state.
2. Slices every forecast and scenario series to the remaining look-ahead window.
3. Solves the deterministic or stochastic model.
4. Returns the shared immediate pump/turbine action.

Only the immediate action is intended for implementation. The optimizer should be called again after the next state and forecasts become available.

## Bayesian DADP policy

The experimental `bayesian_dadp` strategy replaces repeated long look-ahead solves with scenario- and asset-specific continuation values. Each asset is trained independently on a one-dimensional energy grid using a deterministic coordination-price process. Online Bayesian inference updates the probability of the configured persistent scenarios from observed demand, renewable output, import price, and asset inflows.

At stage `t`, the posterior weights scenario-specific operating and
continuation costs:

```text
min over common storage action u and scenario recourse r[w]
    sum over w probability[t,w] * (C[t,w](u,r[w]) + sum over a V[t+1,a,w](E'[w,a]))
```

Demand, renewable output, prices, availability, grid recourse, shortage,
spillage, and next energy remain scenario-specific. Charge/discharge and mode
decisions are shared across the active branches. Each trained value table is
embedded as an adjacent-segment piecewise-linear continuation function. The
decomposed values guide the decision but do not independently dispatch the
assets.

The scenario-adjusted grid import price initializes a projected subgradient
method for the relaxed shared balance. The latter half of the dual iterations
is averaged to recover per-asset energy targets, resolving linear-subproblem
indifference and limiting double-counted future service. Diagnostics expose the
learned price process, scenario dual lower bounds, averaged balance residuals,
and targets. `dadp_coordination_iterations=0` retains the original baseline.
Stronger coordination approximations and statistical upper bounds remain
research milestones. See `docs/bayesian-dadp-design.md` for the algorithm
contract and validation sequence.

### Two-asset joint-DP benchmark

`optimization/benchmarks/joint_dp.py` is a research-only centralized benchmark.
It retains both asset energy levels and the finite-scenario belief in one state,
then enumerates every feasible joint action. Scenarios with identical current
observations remain pooled; distinguishable deterministic observations produce
an exact Bayesian conditioning step. The result is exact on its configured
finite energy grid and observation model, not for the continuous problem.

On the three-period reservoir/battery sanity case, Bayesian DADP matches the 9
by 9 joint-DP benchmark on both configured realized paths. When future demand
is reduced below combined storage capability, the zero-iteration baseline has
a EUR 121.20 (25.9%) gap. Eighty projected dual iterations recover the joint-DP
policy and leave a EUR 0.20 gap between the Lagrangian lower bound and feasible
policy cost. The benchmark is intentionally not exposed as an API planning mode
because its state space grows multiplicatively and exists to measure this
approximation error.

### Out-of-sample validation harness

`optimization/benchmarks/validation.py` is a research-only seeded evaluator.
It varies demand relative to storage capacity, efficiencies, stress priors and
prices, grid congestion, likelihood width, and observation noise. Exact joint
DP, coordinated and zero-iteration DADP, stochastic rolling, and deterministic
rolling policies are evaluated on matched realized paths. JSON and CSV reports
include case-level expected gaps with 95% confidence intervals, path-level
median and 95th-percentile excess cost, offline and online runtime, physical
residuals and limit violations, coordination residuals, and dual bounds.

The corrected six-seed gate still fails: noiseless median excess cost is
12.28% and the noiseless 95th percentile is 204.89%, with physical residuals
below tolerance. Explicit branching removes the former posterior-mean failure.
The remaining dominant case undercharges because the separable projected-dual
value approximation undervalues future scarcity under a binding grid limit.
The next algorithmic work is stronger coordination/value approximation, not a
change to Bayesian weighting or additional storage physics.

## Closed-loop simulation

The simulation is an evaluator around the optimization models; it is not an additional optimization formulation. For each policy and period it executes this loop:

```text
observed state -> optimize the look-ahead -> retain the first action
-> reveal demand, renewable output, price, and inflow
-> apply physical limits -> balance with the grid -> update stored energy
```

Deterministic, stochastic, and Bayesian-DADP policies are evaluated on the same selected realized scenario. This is essential for a fair comparison. The first two reoptimize a rolling look-ahead; Bayesian DADP executes a learned continuation-value policy and updates its scenario beliefs after every observation.

### Physical state transition during simulation

For realized inflow `I_t` and spill `S_t`:

```text
E_{t+1} = E_t + eta_c P^c_t Delta-t - P^d_t Delta-t / eta_d + I_t - S_t
```

If an unforeseen inflow would exceed storage capacity, the excess is recorded as spill. A proposed discharge is clipped if executing it would violate minimum storage. The trace keeps both the proposed and applied actions so this adjustment is visible.

### Realized cost

Each period records:

```text
import price * grid import - export price * grid export
+ variable charge cost + variable discharge cost + spill penalty * spilled inflow
```

Remaining stored energy is valued at the simulation boundary. This prevents a policy from appearing artificially cheap simply because it empties the reservoir before the evaluation ends. The selected realized scenario supplies the operational availability path, falling back to the base profile when it has no override. When availability-adjusted import capacity is exhausted, the residual deficit is recorded and priced as unserved energy. When export capacity binds, renewable energy is curtailed first; any remaining surplus caused by a planned discharge is resolved by clipping that discharge and retaining the energy in storage, subject to its physical bounds.

