# SCOPE documentation

This is the documentation home for the stable SCOPE application. Start here,
then follow the page tree to the level of detail you need.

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
`-- Scientific development
    |-- Energy model and roadmap
    `-- Publication-ready roadmap PDF
```

## Sources of truth

Each subject has one canonical home. Other pages should summarize and link to
it instead of repeating the same detail.

| Classification | Canonical page | What belongs there |
|---|---|---|
| Setup and operation | [Repository README](../README.md) | Installation, startup, tests, and API entry points |
| Project orientation | This page | Plain-language concepts, reading paths, and glossary |
| Software design | [Architecture](architecture.md) | Module boundaries and request-to-result flow |
| Implemented energy equations | [Energy mathematical contract](../backend/app/modules/energy_storage/MODEL.md) | Equations, units, code-field mapping, and implemented assumptions |
| Scientific status and plans | [Energy roadmap](energy-storage-model-and-roadmap.md) | Model review, limitations, milestones, deferred work, and change history |
| Shareable publication | [Roadmap PDF](energy-storage-model-and-roadmap.pdf) | Generated copy of the scientific roadmap; do not edit directly |

Capacity planning is currently a placeholder with prototype implementation.
It does not need a separate mathematical-contract page until its product scope
is defined. Capacity-planning details should not be placed in the energy
documents.

Experimental Bayesian-DADP work is developed and documented separately on its
research branch. Stable documentation should describe only features available
on this branch.

## Reading paths

- **Understand the product:** read this page.
- **Run the application:** continue to the
  [repository README](../README.md#run-with-docker).
- **Change backend or frontend structure:** read
  [Architecture](architecture.md).
- **Review implemented energy equations:** read the
  [Energy mathematical contract](../backend/app/modules/energy_storage/MODEL.md).
- **Review limitations or future work:** read the
  [energy roadmap](energy-storage-model-and-roadmap.md).

## Project overview

SCOPE is a decision-support application. A user describes a planning problem,
the backend converts it into an optimization model, a solver searches for a
good decision, and the UI explains the result.

The active product area is multi-asset energy storage. The capacity-planning
workspace is retained as a prototype placeholder for a possible future
strategic-planning product.

The models do not predict the future. Forecasts, scenarios, prices, and
technical limits are inputs. The models decide what to do with that
information.

## Common workflow

1. Define assets, time periods, costs, limits, and forecasts.
2. Add scenarios when the future is uncertain.
3. Choose a planning method.
4. Solve the optimization problem.
5. Simulate or inspect the recommended actions.
6. Check costs, shortages, physical residuals, and solver status.

The project and request are stored with each run, making it possible to revisit
the exact input that produced a result.

## Product placeholder: capacity planning

The capacity-planning workspace demonstrates how a future product could choose
when capacity should be opened, expanded, or activated. Its current
implementation is a prototype and is not an active research or
product-development scope.

The placeholder remains separate from energy storage. The modules share the
web application and infrastructure, but not their optimization logic.

## Product area: energy storage

The energy workspace coordinates several storage assets, such as a reservoir
and a battery. Each asset has its own capacity, power limits, efficiency, and
operating cost. All assets interact through one shared electricity balance.

At every period, the model decides how much each asset should charge or
discharge. Grid imports, renewable generation, shortages, exports, and storage
losses must still balance physically.

The stable branch provides two control approaches:

| Approach | What it assumes | Main use |
|---|---|---|
| Deterministic | One forecast is treated as correct | Simple baseline and operational comparison |
| Scenario-based stochastic | Several futures are considered in one look-ahead solve | Near-term decisions under uncertainty |

The scenario-based controller is a rolling optimizer, not a complete
multistage dynamic program. It solves again after new information arrives.

## Stable scope

The stable energy model includes multi-asset dispatch, scenario-based
uncertainty, grid ratings and outages, natural inflows and spillage, terminal
energy values, rolling execution, and closed-loop simulation.

Dynamic programming, SDDP, network power flow, reserves, degradation, and
empirically calibrated forecast-error models remain outside the stable scope.
The roadmap owns the detailed upgrade sequence.

## Glossary

| Term | Plain-language meaning |
|---|---|
| Asset state | The amount of energy currently stored |
| Scenario | One possible future trajectory |
| Nonanticipativity | A decision cannot use information that has not arrived yet |
| Rolling horizon | Repeatedly solve from the latest observed state |
| Recourse | A scenario-specific decision made after uncertainty is revealed |
| Terminal value | Credit assigned to energy remaining after the model horizon |
| Physical residual | Numerical error remaining in a balance or state equation |

## Documentation maintenance rules

1. Add new information to its canonical page in the classification table.
2. Link to canonical detail instead of copying it into several pages.
3. Keep the repository README operational and this page conceptual.
4. Keep implemented equations in the mathematical contract.
5. Keep future work and milestone history in the roadmap.
6. Regenerate the PDF after changing the roadmap source; never edit the PDF.
