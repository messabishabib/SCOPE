"""Research-only scaling checks for Bayesian DADP storage portfolios.

The centralized benchmark is deliberately limited to a tiny three-asset
case. Larger portfolios are assessed with operational feasibility, runtime,
and the scenario-wise DADP dual lower bounds; they are not described as exact.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any, Iterable

from ...schemas import (
    EnergyOptimizationRequest,
    EnergyPlanningMode,
    EnergyProject,
    EnergySimulationRequest,
    StorageAsset,
)
from ...services.runs import prepare_rolling_project
from ...services.simulation import (
    _execute_realized_step,
    _summarize_policy,
    simulate,
)
from ..dadp import BayesianDADPPolicy
from ..dadp.beliefs import normalized_probabilities, update_probabilities
from ..stochastic.solve import solve as solve_stochastic
from .joint_dp import MultiAssetJointDPBenchmark
from .validation import (
    DADP_COORDINATED,
    DETERMINISTIC_ROLLING,
    STOCHASTIC_ROLLING,
    ValidationCase,
    ValidationSettings,
    _evaluate_trained_dadp,
    _maximum_physical_residual,
    _observation_path,
    _posterior_diagnostics,
    generate_validation_cases,
)


BAYESIAN_STOCHASTIC_ROLLING = "bayesian_stochastic_rolling"


@dataclass(frozen=True)
class PortfolioScalingSettings:
    asset_counts: tuple[int, ...] = (3, 5, 10)
    horizon_periods: int = 6
    dadp_state_grid_points: int = 17
    dadp_action_grid_points: int = 9
    coordination_iterations: int = 80
    time_limit_seconds: int = 30
    rolling_lookahead_periods: int = 6
    include_operational_baselines: bool = True
    exact_sanity_state_grid_points: int = 3


@dataclass(frozen=True)
class PortfolioPathResult:
    case_id: str
    seed: int
    asset_count: int
    horizon_periods: int
    scenario_id: str
    scenario_probability: float
    policy: str
    total_cost_eur: float
    offline_training_seconds: float
    online_solver_seconds: float
    maximum_physical_residual_mwh: float
    total_unserved_mwh: float
    dual_lower_bound_eur: float | None = None
    cost_to_dual_bound_gap_eur: float | None = None
    cost_to_dual_bound_gap_percent: float | None = None
    coordination_balance_residual_mwh: float | None = None
    final_true_scenario_probability: float | None = None


@dataclass(frozen=True)
class PortfolioScalingSummary:
    asset_count: int
    policy: str
    case_count: int
    path_count: int
    mean_expected_cost_eur: float
    mean_offline_training_seconds: float
    mean_online_solver_seconds: float
    maximum_physical_residual_mwh: float
    mean_expected_cost_to_dual_bound_gap_percent: float | None
    mean_final_true_scenario_probability: float | None


@dataclass(frozen=True)
class ThreeAssetExactSanity:
    case_id: str
    state_grid_points_per_asset: int
    joint_energy_state_count: int
    optimal_expected_cost_eur: float
    runtime_seconds: float
    path_action_counts: dict[str, tuple[int, ...]]


@dataclass(frozen=True)
class PortfolioScalingReport:
    settings: PortfolioScalingSettings
    cases: tuple[dict[str, Any], ...]
    path_results: tuple[PortfolioPathResult, ...]
    summaries: tuple[PortfolioScalingSummary, ...]
    exact_sanity: ThreeAssetExactSanity | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "settings": asdict(self.settings),
            "cases": list(self.cases),
            "path_results": [asdict(item) for item in self.path_results],
            "summaries": [asdict(item) for item in self.summaries],
            "exact_sanity": asdict(self.exact_sanity) if self.exact_sanity else None,
        }

    def write_json(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return destination

    def write_csv(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        rows = [asdict(item) for item in self.path_results]
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
            if rows:
                writer.writeheader()
                writer.writerows(rows)
        return destination


def generate_portfolio_scaling_cases(
    seeds: Iterable[int],
    *,
    asset_counts: Iterable[int] = (3, 5, 10),
    horizon_periods: int = 6,
) -> tuple[ValidationCase, ...]:
    """Expand seeded two-asset cases with reproducible heterogeneous assets."""
    counts = tuple(asset_counts)
    if not counts or any(count < 3 for count in counts):
        raise ValueError("asset_counts must contain values of at least three")
    base_cases = generate_validation_cases(seeds, horizon_periods=horizon_periods)
    cases = []
    for base in base_cases:
        for asset_count in counts:
            project = _expand_project(base.project, asset_count)
            total_capacity = sum(item.energy_capacity_mwh for item in project.storages)
            cases.append(ValidationCase(
                case_id=f"{base.case_id}-a{asset_count}",
                seed=base.seed,
                project=project,
                parameters={
                    **base.parameters,
                    "storage_count": asset_count,
                    "combined_storage_capacity_mwh": total_capacity,
                    "future_demand_mwh": project.demand_mwh[-1],
                    "grid_import_capacity_mw": project.grid_import_capacity_mw,
                },
                observation_noise_std_fraction=base.observation_noise_std_fraction,
                belief_std_fraction=base.belief_std_fraction,
            ))
    return tuple(cases)


def run_portfolio_scaling(
    cases: Iterable[ValidationCase],
    settings: PortfolioScalingSettings | None = None,
) -> PortfolioScalingReport:
    settings = settings or PortfolioScalingSettings()
    case_list = tuple(cases)
    if not case_list:
        raise ValueError("at least one portfolio scaling case is required")
    if settings.rolling_lookahead_periods < 1:
        raise ValueError("rolling_lookahead_periods must be at least one")
    validation_settings = ValidationSettings(
        dadp_state_grid_points=settings.dadp_state_grid_points,
        dadp_action_grid_points=settings.dadp_action_grid_points,
        coordination_iterations=settings.coordination_iterations,
        time_limit_seconds=settings.time_limit_seconds,
        include_zero_coordination=False,
        include_operational_baselines=settings.include_operational_baselines,
    )
    rows: list[PortfolioPathResult] = []
    metadata = []
    for case in case_list:
        asset_count = len(case.project.storages)
        probabilities = normalized_probabilities(case.project)
        metadata.append({
            "case_id": case.case_id,
            "seed": case.seed,
            "asset_count": asset_count,
            "horizon_periods": case.project.number_of_periods,
            "combined_storage_capacity_mwh": sum(
                item.energy_capacity_mwh for item in case.project.storages
            ),
            "scenario_probabilities": probabilities,
        })
        started = perf_counter()
        trained = BayesianDADPPolicy.train(
            case.project,
            state_grid_points=settings.dadp_state_grid_points,
            action_grid_points=settings.dadp_action_grid_points,
            coordination_iterations=settings.coordination_iterations,
            observation_std_fraction=case.belief_std_fraction,
        )
        training_seconds = perf_counter() - started
        for scenario in case.project.scenarios:
            observations = _observation_path(case, scenario)
            result = _evaluate_trained_dadp(
                case,
                trained,
                scenario,
                validation_settings,
                observations,
            )
            posterior = _posterior_diagnostics(result, scenario.id)
            lower_bound = trained.values.dual_lower_bounds.get(scenario.id)
            gap = None if lower_bound is None else result.costs.total - lower_bound
            rows.append(PortfolioPathResult(
                case_id=case.case_id,
                seed=case.seed,
                asset_count=asset_count,
                horizon_periods=case.project.number_of_periods,
                scenario_id=scenario.id,
                scenario_probability=probabilities[scenario.id],
                policy=DADP_COORDINATED,
                total_cost_eur=result.costs.total,
                offline_training_seconds=training_seconds,
                online_solver_seconds=result.solver_runtime_seconds,
                maximum_physical_residual_mwh=_maximum_physical_residual(
                    case.project, result
                ),
                total_unserved_mwh=result.total_unserved_mwh,
                dual_lower_bound_eur=lower_bound,
                cost_to_dual_bound_gap_eur=gap,
                cost_to_dual_bound_gap_percent=(
                    None
                    if gap is None
                    else 100.0 * gap / max(abs(lower_bound), 1.0)
                ),
                coordination_balance_residual_mwh=(
                    trained.values.maximum_balance_residual_mwh.get(scenario.id)
                ),
                final_true_scenario_probability=(posterior[0] if posterior else None),
            ))
            if settings.include_operational_baselines:
                rows.extend(_baseline_rows(
                    case,
                    scenario.id,
                    probabilities[scenario.id],
                    settings,
                    observations,
                ))

    exact_case = next(
        (
            case for case in case_list
            if len(case.project.storages) == 3
            and case.project.number_of_periods == 3
            and case.observation_noise_std_fraction == 0
        ),
        None,
    )
    exact_sanity = (
        _run_exact_sanity(exact_case, settings.exact_sanity_state_grid_points)
        if exact_case
        else None
    )
    summaries = tuple(
        _summarize(rows, asset_count, policy)
        for asset_count in sorted({row.asset_count for row in rows})
        for policy in (
            DADP_COORDINATED,
            DETERMINISTIC_ROLLING,
            STOCHASTIC_ROLLING,
            BAYESIAN_STOCHASTIC_ROLLING,
        )
        if any(row.asset_count == asset_count and row.policy == policy for row in rows)
    )
    return PortfolioScalingReport(
        settings=settings,
        cases=tuple(metadata),
        path_results=tuple(rows),
        summaries=summaries,
        exact_sanity=exact_sanity,
    )


def _expand_project(project: EnergyProject, asset_count: int) -> EnergyProject:
    storages = [item.model_copy(deep=True) for item in project.storages]
    templates = (
        (3.0, 0.86, 0.35, 4.0),
        (5.0, 0.93, 0.70, 6.0),
        (2.5, 0.81, 0.15, 3.5),
        (4.0, 0.97, 1.20, 5.0),
    )
    for index in range(2, asset_count):
        capacity, efficiency, variable_cost, power = templates[(index - 2) % len(templates)]
        storages.append(StorageAsset(
            id=f"flex-{index + 1}",
            name=f"Flexible storage {index + 1}",
            energy_capacity_mwh=capacity,
            initial_energy_mwh=0.0,
            terminal_energy_minimum_mwh=0.0,
            maximum_charge_power_mw=power,
            maximum_discharge_power_mw=power,
            charge_efficiency=efficiency,
            discharge_efficiency=efficiency,
            variable_charge_cost_per_mwh=variable_cost,
            variable_discharge_cost_per_mwh=variable_cost,
        ))
    scale = sum(item.energy_capacity_mwh for item in storages) / 12.0
    data = project.model_dump()
    data.update({
        "id": f"{project.id}-a{asset_count}",
        "name": f"{project.name} ({asset_count} assets)",
        "description": "Research-only heterogeneous portfolio scaling case.",
        "storages": [item.model_dump() for item in storages],
        "demand_mwh": [value * scale for value in project.demand_mwh],
        "grid_import_capacity_mw": (
            None
            if project.grid_import_capacity_mw is None
            else project.grid_import_capacity_mw * scale
        ),
    })
    return EnergyProject.model_validate(data)


def _baseline_rows(
    case: ValidationCase,
    scenario_id: str,
    probability: float,
    settings: PortfolioScalingSettings,
    observations,
) -> list[PortfolioPathResult]:
    simulation = simulate(case.project, EnergySimulationRequest(
        policies=[EnergyPlanningMode.deterministic, EnergyPlanningMode.stochastic],
        realized_scenario_id=scenario_id,
        horizon_periods=case.project.number_of_periods,
        lookahead_periods=min(
            settings.rolling_lookahead_periods, case.project.number_of_periods
        ),
        commitment_periods=1,
        time_limit_seconds=settings.time_limit_seconds,
    ))
    by_mode = {item.planning_mode: item for item in simulation.policy_results}
    rows = []
    for mode, policy_name in (
        (EnergyPlanningMode.deterministic, DETERMINISTIC_ROLLING),
        (EnergyPlanningMode.stochastic, STOCHASTIC_ROLLING),
    ):
        result = by_mode[mode]
        rows.append(PortfolioPathResult(
            case_id=case.case_id,
            seed=case.seed,
            asset_count=len(case.project.storages),
            horizon_periods=case.project.number_of_periods,
            scenario_id=scenario_id,
            scenario_probability=probability,
            policy=policy_name,
            total_cost_eur=result.costs.total,
            offline_training_seconds=0.0,
            online_solver_seconds=result.solver_runtime_seconds,
            maximum_physical_residual_mwh=_maximum_physical_residual(
                case.project, result
            ),
            total_unserved_mwh=result.total_unserved_mwh,
        ))
    bayesian_result = _evaluate_bayesian_stochastic_rolling(
        case, scenario_id, observations, settings
    )
    posterior = _posterior_diagnostics(bayesian_result, scenario_id)
    rows.append(PortfolioPathResult(
        case_id=case.case_id,
        seed=case.seed,
        asset_count=len(case.project.storages),
        horizon_periods=case.project.number_of_periods,
        scenario_id=scenario_id,
        scenario_probability=probability,
        policy=BAYESIAN_STOCHASTIC_ROLLING,
        total_cost_eur=bayesian_result.costs.total,
        offline_training_seconds=0.0,
        online_solver_seconds=bayesian_result.solver_runtime_seconds,
        maximum_physical_residual_mwh=_maximum_physical_residual(
            case.project, bayesian_result
        ),
        total_unserved_mwh=bayesian_result.total_unserved_mwh,
        final_true_scenario_probability=(posterior[0] if posterior else None),
    ))
    return rows


def _evaluate_bayesian_stochastic_rolling(
    case: ValidationCase,
    scenario_id: str,
    observations,
    settings: PortfolioScalingSettings,
):
    """Run stochastic MPC with the same Bayesian filter used by DADP."""
    scenario = next(
        item for item in case.project.scenarios if item.id == scenario_id
    )
    probabilities = normalized_probabilities(case.project)
    energies = {
        storage.id: storage.initial_energy_mwh
        for storage in case.project.storages
    }
    steps = []
    for period in range(case.project.number_of_periods):
        planning_request = EnergyOptimizationRequest(
            mode=EnergyPlanningMode.stochastic,
            current_period=period,
            current_energy_mwh_by_storage=energies,
            lookahead_periods=min(
                settings.rolling_lookahead_periods,
                case.project.number_of_periods - period,
            ),
            commitment_periods=1,
            time_limit_seconds=settings.time_limit_seconds,
        )
        planning_project = prepare_rolling_project(case.project, planning_request)
        planning_payload = planning_project.model_dump()
        for scenario_payload in planning_payload["scenarios"]:
            scenario_payload["probability"] = probabilities[scenario_payload["id"]]
        planning_project = EnergyProject.model_validate(planning_payload)
        solution = solve_stochastic(
            planning_project,
            settings.time_limit_seconds,
            commitment_periods=1,
        )
        if not solution.periods:
            raise RuntimeError(
                "Bayesian stochastic rolling returned no action at "
                f"period {period}: {solution.status}"
            )
        planned = solution.periods[0]
        step = _execute_realized_step(
            project=case.project,
            scenario=scenario,
            period=period,
            stored_energies=energies,
            planned_charge_power_mw={
                item.storage_id: item.charge_power_mw
                for item in planned.storage_dispatches
            },
            planned_discharge_power_mw={
                item.storage_id: item.discharge_power_mw
                for item in planned.storage_dispatches
            },
            solve_status=solution.status,
            solver_runtime_seconds=solution.solver_runtime_seconds,
            scenario_probabilities=dict(probabilities),
        )
        steps.append(step)
        energies = {
            item.storage_id: item.stored_energy_end_mwh
            for item in step.storage_steps
        }
        observation = observations[period]
        probabilities = update_probabilities(
            case.project,
            probabilities,
            period,
            observed_demand_mwh=observation.demand_mwh,
            observed_renewable_mwh=observation.renewable_mwh,
            observed_import_price_per_mwh=observation.import_price_per_mwh,
            observed_inflow_mwh_by_storage=observation.inflow_map,
            observation_std_fraction=case.belief_std_fraction,
        )
    return _summarize_policy(
        case.project, EnergyPlanningMode.stochastic, steps, energies
    )


def _run_exact_sanity(
    case: ValidationCase,
    state_grid_points: int,
) -> ThreeAssetExactSanity:
    started = perf_counter()
    benchmark = MultiAssetJointDPBenchmark(
        case.project, state_grid_points=state_grid_points
    )
    expected_cost = benchmark.optimal_expected_cost
    paths = {
        scenario.id: benchmark.evaluate_path(scenario.id)
        for scenario in case.project.scenarios
    }
    runtime = perf_counter() - started
    return ThreeAssetExactSanity(
        case_id=case.case_id,
        state_grid_points_per_asset=state_grid_points,
        joint_energy_state_count=state_grid_points ** len(case.project.storages),
        optimal_expected_cost_eur=expected_cost,
        runtime_seconds=runtime,
        path_action_counts={
            scenario_id: tuple(len(step.actions) for step in path.steps)
            for scenario_id, path in paths.items()
        },
    )


def _summarize(
    rows: list[PortfolioPathResult],
    asset_count: int,
    policy: str,
) -> PortfolioScalingSummary:
    selected = [
        row for row in rows if row.asset_count == asset_count and row.policy == policy
    ]
    by_case: dict[str, list[PortfolioPathResult]] = {}
    for row in selected:
        by_case.setdefault(row.case_id, []).append(row)
    expected_costs = [
        sum(row.scenario_probability * row.total_cost_eur for row in case_rows)
        for case_rows in by_case.values()
    ]
    expected_gaps = [
        sum(
            row.scenario_probability * row.cost_to_dual_bound_gap_percent
            for row in case_rows
            if row.cost_to_dual_bound_gap_percent is not None
        )
        for case_rows in by_case.values()
        if all(row.cost_to_dual_bound_gap_percent is not None for row in case_rows)
    ]
    return PortfolioScalingSummary(
        asset_count=asset_count,
        policy=policy,
        case_count=len(by_case),
        path_count=len(selected),
        mean_expected_cost_eur=mean(expected_costs),
        mean_offline_training_seconds=mean(
            max(row.offline_training_seconds for row in case_rows)
            for case_rows in by_case.values()
        ),
        mean_online_solver_seconds=mean(row.online_solver_seconds for row in selected),
        maximum_physical_residual_mwh=max(
            row.maximum_physical_residual_mwh for row in selected
        ),
        mean_expected_cost_to_dual_bound_gap_percent=(
            mean(expected_gaps) if expected_gaps else None
        ),
        mean_final_true_scenario_probability=(
            mean(
                row.final_true_scenario_probability
                for row in selected
                if row.final_true_scenario_probability is not None
            )
            if any(
                row.final_true_scenario_probability is not None
                for row in selected
            )
            else None
        ),
    )
