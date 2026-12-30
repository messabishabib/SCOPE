# SCOPE documentation

This is the documentation home for SCOPE. Start here, then follow the page tree
to the level of detail you need.

## Page tree

```text
SCOPE documentation
|-- Getting started
|   |-- Project overview                    (this page)
|   `-- Installation and local development (repository README)
|-- Product areas
|   |-- Capacity planning placeholder       (this page)
|   `-- Energy storage overview             (this page)
|-- System design
|   `-- Software architecture
|-- Model reference
|   `-- Energy mathematical contract
`-- Research
    |-- Bayesian DADP design and validation
    |-- Energy model and scientific roadmap
    `-- Publication-ready roadmap PDF
```

## Sources of truth

Each subject has one canonical home. Other pages should summarize and link to
it rather than repeat the same detail.

| Classification | Canonical page | What belongs there | Status |
|---|---|---|---|
| Setup and operation | [Repository README](../README.md) | Installation, startup, tests, API entry points | Maintained |
| Project orientation | This page | Plain-language concepts, reading paths, glossary | Maintained |
| Software design | [Architecture](architecture.md) | Module boundaries and request-to-result flow | Maintained |
| Implemented energy equations | [Energy mathematical contract](../backend/app/modules/energy_storage/MODEL.md) | Equations, units, code-field mapping, implemented assumptions | Maintained |
| Experimental controller | [Bayesian DADP](bayesian-dadp-design.md) | Algorithm, Bayesian update, benchmarks, validation commands and results | Experimental |
| Scientific status and plans | [Energy roadmap](energy-storage-model-and-roadmap.md) | Model review, limitations, milestones, deferred work, change history | Maintained research record |
| Shareable publication | [Roadmap PDF](energy-storage-model-and-roadmap.pdf) | Generated copy of the scientific roadmap | Generated; do not edit directly |

Capacity planning is currently a placeholder with prototype implementation.
It does not need a separate mathematical-contract page until its product scope
is defined. Capacity-planning details should not be placed in the energy
documents.

## Reading paths

Choose the shortest path for your goal:

- **I want to understand the product:** read this page only.
- **I want to run the application:** continue to the
  [repository README](../README.md#run-with-docker).
- **I want to change backend or frontend structure:** read
  [Architecture](architecture.md).
- **I want to review the implemented energy equations:** read the
  [Energy mathematical contract](../backend/app/modules/energy_storage/MODEL.md).
- **I want to understand the dynamic-programming research:** read
  [Bayesian DADP](bayesian-dadp-design.md), then the
  [roadmap](energy-storage-model-and-roadmap.md#development-roadmap).
- **I want the latest validation result:** go directly to the
  [seeded validation section](bayesian-dadp-design.md#seeded-out-of-sample-validation-harness).

## Project overview

SCOPE is a decision-support application. A user describes a planning problem,
the backend converts it into an optimization model, a solver searches for a
good decision, and the UI explains the result.

The repository currently contains two separate workspaces:

| Workspace | Question it answers |
|---|---|
| Capacity planning | Placeholder for a future strategic-planning product |
| Energy storage | When should storage assets charge or discharge, and how should they share limited grid capacity? |

The models do not predict the future. Forecasts, scenarios, prices, and
technical limits are inputs. The models decide what to do with that information.

## Common workflow

Every SCOPE study follows roughly the same path:

1. Define a project: assets, time periods, costs, limits, and forecasts.
2. Add scenarios when the future is uncertain.
3. Choose a planning method.
4. Solve the optimization problem.
5. Simulate or inspect the recommended actions.
6. Check costs, shortages, physical residuals, and solver status.

The project and request are stored with each run. This makes it possible to
revisit the exact input that produced a result.

## Product placeholder: capacity planning

The capacity-planning workspace demonstrates how a future strategic-planning
product could choose when capacity should be opened, expanded, or activated.
Its current implementation is a prototype and is not an active research or
product-development scope.

It supports several views of uncertainty:

- **Deterministic:** optimize for one forecast.
- **Expected cost:** minimize the probability-weighted cost of several scenarios.
- **Risk-aware:** put additional emphasis on poor outcomes.
- **Worst case:** protect against the most expensive configured scenario.

The placeholder remains separate from energy storage. The modules share the
web application and infrastructure, but not their optimization logic.

## Product area: energy storage

The energy workspace coordinates several storage assets, such as a reservoir
and a battery. Each asset has its own capacity, power limits, efficiency, and
operating cost. All assets interact through one shared electricity balance.

At every period, the model decides how much each asset should charge or
discharge. Grid imports, renewable generation, shortages, exports, and storage
losses must still balance physically.

There are three main control approaches:

| Approach | What it assumes | Main use |
|---|---|---|
| Deterministic | One forecast is treated as correct | Simple baseline and operational comparison |
| Scenario-based stochastic | Several futures are considered in one look-ahead solve | Near-term decisions under uncertainty |
| Bayesian DADP | Scenario probabilities are updated as observations arrive, while precomputed future values guide decisions | Experimental dynamic controller |

The scenario-based controller is a rolling optimizer, not a complete
multistage dynamic program. It solves again after new information arrives.

## Bayesian DADP in plain language

The name combines two ideas:

- **Bayesian learning** updates how likely each scenario is.
- **Dual approximate dynamic programming (DADP)** estimates the future value of
  stored energy without building one enormous joint dynamic program.

The controller runs in two parts.

### Before operation

For every storage asset and scenario, it calculates an approximate value of
having different amounts of energy available at future times. Assets are first
treated separately so this calculation remains manageable. Coordination prices
and portfolio scarcity cuts then account for their shared use of the grid and
demand.

### During operation

For each period, the controller:

1. starts with the current energy levels and scenario probabilities;
2. chooses one common charge/discharge action before the true scenario is known;
3. applies the action to the realized system;
4. observes demand, renewable output, import price, and storage inflows;
5. updates the scenario probabilities;
6. repeats for the next period.

The posterior probabilities weight the cost of each scenario. The model does
not average all scenario inputs into one artificial forecast before optimizing.

## Bayesian likelihood

A likelihood measures how compatible an observation is with a scenario.

In the thesis that inspired this architecture, daily patient arrivals are
integer counts, so the likelihood is Poisson. In SCOPE, demand, renewable
production, prices, and inflows are continuous measurements, so the current
research model assumes Gaussian observation errors.

The Bayesian structure comes from the thesis; the Gaussian distribution is an
energy-specific modelling assumption. It has been tested for internal
consistency on synthetic data, but it has not yet been estimated from real
forecast errors.

## Centralized benchmark

DADP is an approximation: it simplifies the future-value calculation so the
method can eventually scale to more assets and longer horizons. A small
reference problem measures the cost of that simplification.

The centralized joint DP keeps all storage energy levels together and checks
all joint actions. The maintained quality gate uses two assets, while a coarse
three-asset case is retained as a structural sanity check. Larger exact cases
are impractical because the joint state and action spaces grow rapidly.

Two reference versions are used:

- **Exact-information joint DP:** used when observations are noiseless.
- **Matched-information joint DP:** receives the same noisy observations and
  uses the same Bayesian update as DADP.

The matched comparison prevents information loss from being incorrectly
reported as DADP approximation error.

## Current research result

The maintained experiment contains two assets and two persistent scenarios.
Across 100 three-period calibration cases and 100 untouched holdout cases:

- the median DADP excess cost is 0%;
- the 95th-percentile excess is 0.48% on calibration and 0.54% on holdout;
- with 10% observation noise, the corresponding values are 0.71% and 0.90%;
- physical balance residuals remain at numerical round-off scale.

A longer-horizon extension adds repeated shared low/high price opportunities
between the initial signal and terminal stress event. On 30 six-period
calibration cases, p95 excess cost is 0.97%; on 30 untouched holdout cases it
is 0.10%. Median excess is 0% in both samples. Three-seed 12- and 24-period
scaling checks also pass, with p95 values of 0.47% and 0.24%, respectively.

A separate three-seed, six-period scaling check uses heterogeneous portfolios
of 3, 5, and 10 assets. DADP has lower mean expected cost than both rolling
controls at every tested size, and maximum physical residual is 1.30e-14 MWh.
Training time rises from 1.15 seconds at 3 assets to 3.12 seconds at 10 assets.
However, cost-to-dual-bound gaps widen from 15.2% to 19.4%, so this is evidence
of feasible scaling and competitive control—not a near-optimality proof.

In a 24-period follow-up, rolling lookahead is limited to six periods. DADP is
0.8-1.1% cheaper than fixed-prior stochastic rolling, but differs by less than
0.07% from stochastic rolling given the same Bayesian updates. Bayesian
learning therefore explains nearly all of the measured improvement. Bayesian
rolling is also faster online in the current implementation. DADP needs a test
with genuinely longer-duration opportunity costs before it can be justified as
a replacement for rolling control.

That test now uses a 48-period horizon and a slow 36 MWh reservoir. A sustained
grid derating starts at period 36, outside the six-period rolling window. Across
three noisy observation seeds, DADP stores 24.66 MWh on the stress path before
rolling can see the event, eliminates shortage, and reduces expected cost by
46.87% relative to Bayesian rolling. The experiment also corrected local DP
transitions for assets whose hourly power movement is smaller than one energy-
grid step. This is strong controlled evidence for long-duration continuation
value, but not yet broad statistical validation.

A seeds 0-9 sensitivity sweep varies one assumption at a time. Mean DADP savings
are 28.20% with a milder grid derating, 22.52% with a 10% stress prior, and
46.21% when signals are weaker and observation noise doubles. Worst-seed savings
remain above 21%, and DADP eliminates expected shortage to numerical tolerance
in every condition. This supports the long-horizon mechanism across the sampled
observation noise paths.

A separate three-seed boundary test doubles Bayesian rolling lookahead from six
to 12 periods. Rolling expected shortage improves from 8.02 to 5.00 MWh, but
DADP still costs 35.43% less on average (95% Student-t interval 30.23-40.62%;
worst seed 33.01%) and passes every acceptance condition. The longer window
reduces, but does not eliminate, the value of preparing the slow reservoir.

The long-duration design has also been scaled proportionally to 5 and 10
assets, preserving demand, grid, storage-energy, and storage-power ratios.
Across seeds 0-2, DADP saves 46.93% and 46.39%, respectively, versus matched
Bayesian rolling. At 10 assets it reduces expected shortage from 26.87 to 0.35
MWh; the mean finite-grid dual gap is 2.03% and maximum physical residual is
3.55e-15 MWh. This supports the mechanism at larger portfolio sizes, but remains
a controlled three-seed result.

A fixed heterogeneous version varies individual asset sizes by +/-25%,
efficiencies by +/-3 percentage points, and operating costs by +/-30%, while
preserving aggregate storage energy and power. Across seeds 0-9, DADP mean
savings are 42.40% at 5 assets and 43.04% at 10; worst-seed savings are 39.61%
and 40.66%. Expected shortage falls from 12.83 to 0.97 MWh and from 25.80 to
1.61 MWh. Physical residuals remain below 3.56e-15 MWh. The result is only a
partial pass under the original pathwise gap criterion: maximum pathwise dual
gaps reach 41.60% and 39.85%.

The opt-in adaptive-cut variant later passed a separate 5% probability-weighted
cost-to-bound criterion in all 20 heterogeneous holdout cases on seeds 200-209.
Mean gaps are 2.50% for 5 assets and 1.74% for 10; the worst is 4.71%.
This criterion is not the same as the earlier pathwise gap. An experimental
solver-reuse option reduced runtime but failed the 5% criterion on one of six
cases, and remains disabled by default.

These results show that the implementation behaves well on the current
controlled experiment. The 12- and 24-period results are smoke tests, not
statistical validation. None of the results prove performance across broad
portfolio samples, changing regimes, or real forecast-error distributions. The
[Bayesian DADP page](bayesian-dadp-design.md#seeded-out-of-sample-validation-harness)
owns the detailed validation record.

## Stable and experimental areas

The deterministic and scenario-based operational models are the stable
baseline. Their equations, simulation accounting, and API behavior are covered
by regression tests.

Bayesian DADP and the centralized dynamic-programming benchmarks are research
features. They are intentionally kept separate from the base operational
models and are not yet production claims.

The next research task is to evaluate 15-minute historical market and system
data, including negative prices and likelihood estimation from forecast errors.

## Glossary

| Term | Plain-language meaning |
|---|---|
| Asset state | The amount of energy currently stored |
| Scenario | One possible persistent future trajectory |
| Prior | Scenario probabilities before a new observation |
| Posterior | Updated probabilities after an observation |
| Likelihood | How well an observation agrees with a scenario |
| Nonanticipativity | A decision cannot use information that has not arrived yet |
| Value function | Estimated future cost associated with a state |
| DADP | A decomposition method that approximates future values asset by asset |
| Scarcity cut | A linear approximation that restores the shared value of limited future capacity |
| Joint DP | A small centralized dynamic program used as a benchmark |
| State grid | Discrete energy levels used by a dynamic-programming calculation |
| 9 by 9 grid | Nine possible energy levels for each of two benchmark assets |
| Quadrature | Weighted representative observations used to approximate an integral |
| Physical residual | Numerical error remaining in a balance or state equation |

## Documentation maintenance rules

To keep this hierarchy useful:

1. Add new information to its canonical page in the classification table.
2. Link to canonical detail instead of copying it into several pages.
3. Keep the repository README operational and this page conceptual.
4. Keep implemented equations in the mathematical contract.
5. Keep experimental algorithm details and measured results in the DADP page.
6. Keep future work and milestone history in the roadmap.
7. Regenerate the PDF after changing the roadmap source; never edit the PDF.
