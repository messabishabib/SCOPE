# SCOPE — Decision Support Platform

SCOPE is an open-source portfolio of optimization-based decision-aiding tools. It turns operational and strategic planning questions into explicit mathematical models, solves them with Pyomo and HiGHS, and presents the trade-offs in an interactive web application.

[![CI](https://github.com/messabishabib/SCOPE/actions/workflows/ci.yml/badge.svg)](https://github.com/messabishabib/SCOPE/actions/workflows/ci.yml)
[![Portfolio showcase](https://img.shields.io/badge/portfolio-showcase-31c3a5)](https://scope-decision-tools.lavishmoat129.chatgpt.site)

## Explore online

[Open the SCOPE portfolio showcase](https://scope-decision-tools.lavishmoat129.chatgpt.site) to explore the two decision workspaces, model pipeline, scientific documentation, and current research roadmap.

[![SCOPE Decision Hub](docs/assets/scope-decision-hub.png)](https://scope-decision-tools.lavishmoat129.chatgpt.site)

The online showcase is a static, presentation-focused demonstration. Run the repository locally to execute the real Pyomo/HiGHS optimization models and persist results.

### Application views

| Capacity planning | Multi-asset energy storage |
| --- | --- |
| ![Capacity planning workspace](docs/assets/scope-capacity-planning.png) | ![Energy storage workspace with two storage units](docs/assets/scope-energy-storage.png) |

The current release contains two independent decision workspaces:

| Workspace | Decision | Methods |
| --- | --- | --- |
| Capacity planning | Placeholder for a future strategic-planning product | Prototype deterministic, stochastic, risk-aware, and worst-case modes |
| Energy storage | How should a portfolio of storage assets charge, discharge, and interact with the grid? | Deterministic dispatch, scenario-based stochastic dispatch, experimental Bayesian DADP, closed-loop simulation |

## Why this project

SCOPE is designed as both a working application and a transparent research artifact. Model assumptions, constraints, solver diagnostics, scenario performance, and known limitations are documented so decisions can be reviewed rather than treated as black-box recommendations.

## Highlights

- Multi-asset energy-storage portfolios with asset-specific power, energy, efficiency, cost, inflow, and optimized spillage
- Optional grid import/export capacities enforced consistently in optimization and closed-loop simulation
- Time-varying grid availability with scenario-specific deratings and complete outages
- Explicit nonanticipativity for scenario-based decisions before uncertainty is revealed
- Rolling-horizon reoptimization from the observed physical state
- Closed-loop comparison of deterministic and stochastic policies on the same realized path
- Capacity-planning placeholder with prototype expansion and activation workflows
- Reproducible run snapshots, persisted results, CSV export, and solver diagnostics
- React decision dashboard, FastAPI service, SQLite persistence, and Docker-based startup
- Scientific model documentation with equations, limitations, validation guidance, and an upgrade roadmap

## Documentation

Start at the [SCOPE documentation home](docs/README.md). It explains the
project in plain language and organizes every specialist page by category and
source of truth. This keeps setup, architecture, implemented equations,
research results, and future plans from being repeated across documents.

## Project layout

The backend and frontend use the same module boundaries:

```text
backend/app/
|-- core/                         shared identifiers and infrastructure
|-- database/                     shared SQLAlchemy session and metadata
|-- modules/
|   |-- capacity_planning/        API, schemas, optimization, services, persistence
|   `-- energy_storage/           API, schemas, optimization, simulation, persistence
`-- main.py                       application composition only

frontend/src/
|-- app/                          platform shell and Decision Hub
|-- modules/
|   |-- capacity_planning/        capacity workspace and components
|   `-- energy_storage/           energy workspace and simulation
|-- shared/                       API client, contracts, and reusable UI
`-- main.tsx                      frontend composition root
```

Module code may depend on shared infrastructure, but one decision module should not import implementation details from another module. Existing API paths and database table names are preserved across this refactor.

## Run with Docker

```bash
docker compose up --build
```

Open http://localhost:5173. The API is at http://localhost:8000/docs.

Individual workspaces can also be opened directly:

- Capacity planning: http://localhost:5173/?module=capacity
- Energy storage: http://localhost:5173/?module=energy

## Run for development

Backend (Python 3.11+):

```bash
cd backend
python -m venv .venv
.venv/Scripts/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Frontend (Node 24+), in another terminal:

```bash
cd frontend
npm install
npm run dev
```

## Test

```bash
cd backend
python -m pytest

cd ../frontend
npm run build
```

The same checks run automatically on every push and pull request through GitHub Actions.

## Build the scientific energy-model PDF

Quarto and Google Chrome or Microsoft Edge are required. On Windows, build the publication-ready PDF with:

```powershell
.\scripts\build-energy-model-pdf.cmd
```

The maintained source is `docs/energy-storage-model-and-roadmap.md`; the command creates `docs/energy-storage-model-and-roadmap.pdf`. Quarto also creates an intermediate self-contained HTML preview under `docs/_build/`, which is excluded from version control.

## API workflow

1. `GET /api/projects`
2. `POST /api/projects/{id}/runs` with `{"mode":"deterministic","scenario_id":"baseline"}`
3. Poll `GET /api/runs/{run_id}` until it reaches a terminal state
4. Download `/api/runs/{run_id}/export.csv`

## Current boundaries

Stable energy capabilities include:

- deterministic and scenario-based multi-storage dispatch;
- grid limits, deratings, outages, natural inflows, spillage, and terminal values;
- rolling execution, closed-loop simulation, persisted runs, and CSV export.

Bayesian DADP is an experimental research controller. It passes the present
two-asset three- and six-period calibration and holdout tests against a
centralized benchmark receiving the same information. Twelve- and 24-period
cycling cases also pass small scaling checks. A separate 3/5/10-asset run is
physically feasible and beats both rolling controls in its three-seed sample,
but its 15-19% dual-bound gaps do not prove near-optimality. Broader portfolios,
full-day samples, and likelihood estimation from real forecast errors are not
yet validated.

With a 24-period horizon and six-period rolling lookahead, DADP differs by less
than 0.07% from a stochastic rolling controller given the same Bayesian updates.
The current evidence therefore supports Bayesian learning, but does not yet
show a material economic advantage for DADP continuation values.

A targeted 48-period long-duration case does show that advantage. With scarcity
outside the six-period rolling window, DADP prepares a slow reservoir early,
eliminates expected shortage to numerical tolerance, and costs 46.87% less than
Bayesian stochastic rolling across three noisy observation seeds. This remains
a controlled research result rather than a production claim.

A seeds 0-9 sensitivity sweep also passes every pre-registered gate. Mean DADP
savings are 28.20% under milder scarcity, 22.52% with only a 10% stress prior,
and 46.21% with weaker signals and doubled observation noise. Worst-seed savings
remain 27.58%, 21.26%, and 46.21%, respectively, while DADP reduces expected
shortage to numerical tolerance. The separate 12-period-lookahead boundary test
also passes on seeds 0-2: DADP costs EUR 8,748.58 versus EUR 13,557.71 for
Bayesian rolling, a 35.43% saving, while expected rolling shortage falls from
8.02 to 5.00 MWh. Doubling the online window helps rolling control, but does
not remove the value of preparing the slow reservoir before scarcity is visible.

The same 48-period design now scales proportionally to 5 and 10 assets while
preserving demand, grid, storage-energy, and storage-power ratios. Across seeds
0-2, DADP saves 46.93% at 5 assets and 46.39% at 10 assets relative to matched
Bayesian rolling. At 10 assets it reduces expected shortage from 26.87 to 0.35
MWh, with a 2.03% mean finite-grid dual gap and negligible physical residual.

A harder heterogeneous seeds 0-9 sweep varies individual asset size,
efficiency, and operating cost while preserving aggregate energy and power.
DADP retains 42.40% mean saving at 5 assets and 43.04% at 10; worst-seed
savings remain 39.61% and 40.66%. It also reduces expected shortage from
12.83 to 0.97 MWh and from 25.80 to 1.61 MWh. However, maximum pathwise
finite-grid dual gaps widen to 41.60% and 39.85%, so the economic and
feasibility checks pass but the original pathwise 5% gap criterion fails.

An opt-in adaptive-cut variant was subsequently tested on heterogeneous seeds
200-209. All 20 cases pass a 5% probability-weighted cost-to-dual-bound gap
criterion; mean gaps are 2.50% for 5 assets and 1.74% for 10. This is a
controlled synthetic holdout, not validation on operational data. Experimental
solver reuse is faster, but one of six cases exceeded the 5% criterion, so it
remains disabled by default. See the [DADP design](docs/bayesian-dadp-design.md)
for the results, runtime limitations, and the distinction between gap measures.

Full iterative SDDP, Excel import/export, authentication, and production-grade
distributed jobs are not implemented.

## Roadmap

The operational MILP baseline is frozen so the active research can focus on
dynamic programming. After the first longer-horizon and heterogeneous-
portfolio checks, a controlled long-duration scarcity case now demonstrates
value beyond the six-period rolling window, including a controlled 5/10-asset
replication. The next step is to support historical market data and test
15-minute operation, including negative prices and realistic observation
timing. The
[scientific roadmap](docs/energy-storage-model-and-roadmap.md#development-roadmap)
records the detailed sequence.

The maintained 100-case research gate is:

```powershell
cd backend
python scripts/validate_bayesian_dadp.py `
  --seed-count 100 `
  --horizon-periods 3 `
  --skip-zero-coordination `
  --skip-operational-baselines `
  --benchmark-quadrature-points 5
```

The [Bayesian DADP design](docs/bayesian-dadp-design.md#seeded-out-of-sample-validation-harness)
documents holdout, misspecification, export, and convergence options.

## License

Released under the [MIT License](LICENSE).

