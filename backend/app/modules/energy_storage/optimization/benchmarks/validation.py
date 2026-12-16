"""Seeded out-of-sample validation for the experimental Bayesian-DADP policy.

This module is deliberately research-only.  It generates small two-storage
problems for which the centralized joint DP remains tractable, evaluates every
policy on the same realized paths, and reports statistical and physical
diagnostics.  Nothing here is exposed as a production planning mode.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from math import log, sqrt
from pathlib import Path
from statistics import median, stdev
from time import perf_counter
from typing import Any, Iterable

from ...schemas import (
    EnergyPlanningMode,
    EnergyProject,
    EnergyScenario,
    EnergySimulationPolicyResult,
    EnergySimulationRequest,
    StorageAsset,
)
from ...services.simulation import (
    _execute_realized_step,
    _summarize_policy as summarize_simulated_policy,
    simulate,
)
from ..dadp import BayesianDADPPolicy
from ..dadp.beliefs import normalized_probabilities
from .joint_dp import (
    JointDPObservation,
    NoisyTwoAssetJointDPBenchmark,
    TwoAssetJointDPBenchmark,
)


JOINT_DP = "joint_dp"
JOINT_DP_MATCHED_INFORMATION = "joint_dp_matched_information"
DADP_COORDINATED = "dadp_coordinated"
DADP_ZERO_COORDINATION = "dadp_zero_coordination"
STOCHASTIC_ROLLING = "stochastic_rolling"
DETERMINISTIC_ROLLING = "deterministic_rolling"


@dataclass(frozen=True)
class ValidationCase:
    case_id: str
    seed: int
    project: EnergyProject
    parameters: dict[str, float | int | str | None]
    observation_noise_std_fraction: float = 0.0
    belief_std_fraction: float = 0.10


@dataclass(frozen=True)
class ValidationSettings:
    benchmark_state_grid_points: int = 9
    benchmark_quadrature_points: int = 5
    dadp_state_grid_points: int = 17
    dadp_action_grid_points: int = 9
    coordination_iterations: int = 80
    time_limit_seconds: int = 30
    include_zero_coordination: bool = True
    include_operational_baselines: bool = True


@dataclass(frozen=True)
class PathValidationResult:
    case_id: str
    seed: int
    scenario_id: str
    scenario_probability: float
    policy: str
    total_cost_eur: float
    exact_cost_eur: float
    cost_gap_eur: float
    signed_gap_percent: float
    excess_cost_percent: float
    offline_training_seconds: float
    online_solver_seconds: float
    maximum_physical_residual_mwh: float
    total_unserved_mwh: float
    observation_noise_std_fraction: float
    exact_information_comparable: bool
    matched_information_comparable: bool
    reference_policy: str
    final_true_scenario_probability: float | None = None
    mean_posterior_brier_score: float | None = None
    mean_posterior_log_loss: float | None = None
    coordination_balance_residual_mwh: float | None = None
    dual_lower_bound_eur: float | None = None
    exact_to_dual_bound_gap_eur: float | None = None


@dataclass(frozen=True)
class PolicyValidationSummary:
    policy: str
    case_count: int
    path_count: int
    mean_expected_cost_eur: float
    mean_expected_gap_eur: float
    mean_expected_excess_percent: float
    confidence_interval_95_low_percent: float
    confidence_interval_95_high_percent: float
    median_path_excess_percent: float
    percentile_95_path_excess_percent: float
    maximum_physical_residual_mwh: float
    maximum_coordination_balance_residual_mwh: float | None
    mean_offline_training_seconds: float
    mean_online_solver_seconds: float
    mean_final_true_scenario_probability: float | None
    mean_posterior_brier_score: float | None
    mean_posterior_log_loss: float | None


@dataclass(frozen=True)
class AcceptanceAssessment:
    policy: str
    comparable_path_count: int
    median_excess_percent: float
    percentile_95_excess_percent: float
    maximum_physical_residual_mwh: float
    median_target_percent: float
    percentile_95_target_percent: float
    residual_tolerance_mwh: float
    passed: bool
    basis: str


@dataclass(frozen=True)
class StratumValidationSummary:
    dimension: str
    value: str
    case_count: int
    path_count: int
    mean_expected_excess_percent: float
    median_path_excess_percent: float
    percentile_95_path_excess_percent: float
    maximum_physical_residual_mwh: float
    mean_final_true_scenario_probability: float
    mean_posterior_brier_score: float


@dataclass(frozen=True)
class ValidationReport:
    settings: ValidationSettings
    cases: tuple[dict[str, Any], ...]
    path_results: tuple[PathValidationResult, ...]
    summaries: tuple[PolicyValidationSummary, ...]
    stratum_summaries: tuple[StratumValidationSummary, ...]
    acceptance: AcceptanceAssessment

    def to_dict(self) -> dict[str, Any]:
        return {
            "settings": asdict(self.settings),
            "cases": list(self.cases),
            "path_results": [asdict(item) for item in self.path_results],
            "summaries": [asdict(item) for item in self.summaries],
            "stratum_summaries": [asdict(item) for item in self.stratum_summaries],
            "acceptance": asdict(self.acceptance),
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


@dataclass(frozen=True)
class BenchmarkConvergencePoint:
    case_id: str
    seed: int
    state_grid_points: int
    optimal_expected_cost_eur: float
    change_from_previous_eur: float | None
    relative_change_from_previous_percent: float | None
    runtime_seconds: float
    path_costs_eur: dict[str, float]


@dataclass(frozen=True)
class BenchmarkConvergenceReport:
    grid_points: tuple[int, ...]
    points: tuple[BenchmarkConvergencePoint, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "grid_points": list(self.grid_points),
            "points": [asdict(item) for item in self.points],
        }

    def write_json(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return destination

    def write_csv(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for point in self.points:
            base = asdict(point)
            path_costs = base.pop("path_costs_eur")
            for scenario_id, path_cost in path_costs.items():
                rows.append({**base, "scenario_id": scenario_id, "path_cost_eur": path_cost})
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
            if rows:
                writer.writeheader()
                writer.writerows(rows)
        return destination


def generate_validation_cases(
    seeds: Iterable[int] = range(6),
    *,
    calibrated_beliefs: bool = True,
    horizon_periods: int = 3,
) -> tuple[ValidationCase, ...]:
    """Create reproducible finite-grid benchmark cases from discrete parameters.

    Calibrated cases give the filter the same relative standard deviation used
    to generate measurements. Set ``calibrated_beliefs=False`` to retain a
    deliberately misspecified likelihood-width stress test.
    """
    if horizon_periods < 3:
        raise ValueError("horizon_periods must be at least three")

    cases = []
    for seed in seeds:
        rng = random.Random(seed)
        future_demand = rng.choice([6.2, 8.0, 10.0, 12.0])
        reservoir_efficiency = rng.choice([0.75, 0.80, 0.875])
        battery_efficiency = rng.choice([0.90, 0.95, 1.0])
        stress_probability = rng.choice([0.05, 0.15, 0.30])
        stress_price_multiplier = rng.choice([3.0, 5.0, 7.0])
        grid_import_capacity = rng.choice([None, 8.0, 12.0])
        stress_grid_availability = rng.choice([0.5, 0.75, 1.0])
        if grid_import_capacity is None:
            stress_grid_availability = 1.0
        leading_indicator = rng.choice([1.25, 1.5, 2.0])
        second_period_price = rng.choice([15.0, 20.0, 30.0])
        observation_noise = (0.0, 0.05, 0.10)[seed % 3]
        sampled_belief_std = rng.choice([0.05, 0.10, 0.20])
        belief_std = (
            max(observation_noise, 1e-3)
            if calibrated_beliefs
            else sampled_belief_std
        )
        case_id = f"seed-{seed}-h{horizon_periods}"
        project = _validation_project(
            case_id=case_id,
            horizon_periods=horizon_periods,
            future_demand=future_demand,
            reservoir_efficiency=reservoir_efficiency,
            battery_efficiency=battery_efficiency,
            stress_probability=stress_probability,
            stress_price_multiplier=stress_price_multiplier,
            grid_import_capacity=grid_import_capacity,
            stress_grid_availability=stress_grid_availability,
            leading_indicator=leading_indicator,
            second_period_price=second_period_price,
        )
        parameters: dict[str, float | int | str | None] = {
            "horizon_periods": horizon_periods,
            "intermediate_high_price_per_mwh": max(
                35.0, second_period_price + 10.0
            ),
            "future_demand_mwh": future_demand,
            "combined_storage_capacity_mwh": 12.0,
            "reservoir_efficiency": reservoir_efficiency,
            "battery_efficiency": battery_efficiency,
            "stress_probability": stress_probability,
            "stress_price_multiplier": stress_price_multiplier,
            "grid_import_capacity_mw": grid_import_capacity,
            "stress_grid_availability": stress_grid_availability,
            "leading_indicator_multiplier": leading_indicator,
            "second_period_price_per_mwh": second_period_price,
            "observation_noise_std_fraction": observation_noise,
            "belief_std_fraction": belief_std,
            "belief_calibration": (
                "matched" if calibrated_beliefs else "misspecified"
            ),
        }
        cases.append(ValidationCase(
            case_id=case_id,
            seed=seed,
            project=project,
            parameters=parameters,
            observation_noise_std_fraction=observation_noise,
            belief_std_fraction=belief_std,
        ))
    return tuple(cases)


def run_validation(
    cases: Iterable[ValidationCase],
    settings: ValidationSettings | None = None,
) -> ValidationReport:
    """Evaluate exact, DADP, and optional rolling policies on matched paths."""
    settings = settings or ValidationSettings()
    case_list = tuple(cases)
    if not case_list:
        raise ValueError("at least one validation case is required")
    rows: list[PathValidationResult] = []
    case_metadata: list[dict[str, Any]] = []
    for case in case_list:
        case_metadata.append({
            "case_id": case.case_id,
            "seed": case.seed,
            "parameters": dict(case.parameters),
            "scenario_probabilities": normalized_probabilities(case.project),
            "strata": _case_strata(case),
        })
        exact_paths, exact_offline_seconds, exact_online_seconds = _benchmark_paths(
            case, settings.benchmark_state_grid_points
        )
        observation_paths = {
            scenario.id: _observation_path(case, scenario)
            for scenario in case.project.scenarios
        }
        if case.observation_noise_std_fraction > 0:
            reference_paths, reference_offline_seconds, reference_online_seconds = (
                _matched_information_benchmark_paths(
                    case,
                    settings.benchmark_state_grid_points,
                    settings.benchmark_quadrature_points,
                    observation_paths,
                )
            )
            reference_policy = JOINT_DP_MATCHED_INFORMATION
        else:
            reference_paths = exact_paths
            reference_offline_seconds = exact_offline_seconds
            reference_online_seconds = exact_online_seconds
            reference_policy = JOINT_DP
        probabilities = normalized_probabilities(case.project)
        for scenario in case.project.scenarios:
            exact = exact_paths[scenario.id]
            rows.append(_path_row(
                case, scenario.id, probabilities[scenario.id], JOINT_DP,
                total_cost=exact.total_cost,
                exact_cost=exact.total_cost,
                offline_seconds=exact_offline_seconds,
                online_seconds=exact_online_seconds[scenario.id],
                physical_residual=0.0,
                unserved=_exact_unserved_energy(case.project, scenario, exact),
                reference_policy=JOINT_DP,
                matched_information_comparable=(
                    case.observation_noise_std_fraction == 0.0
                ),
            ))
            if reference_policy == JOINT_DP_MATCHED_INFORMATION:
                matched = reference_paths[scenario.id]
                rows.append(_path_row(
                    case, scenario.id, probabilities[scenario.id], reference_policy,
                    total_cost=matched.total_cost,
                    exact_cost=matched.total_cost,
                    offline_seconds=reference_offline_seconds,
                    online_seconds=reference_online_seconds[scenario.id],
                    physical_residual=0.0,
                    unserved=_exact_unserved_energy(case.project, scenario, matched),
                    reference_policy=reference_policy,
                    matched_information_comparable=True,
                ))

        dadp_policies = [(DADP_COORDINATED, settings.coordination_iterations)]
        if settings.include_zero_coordination:
            dadp_policies.append((DADP_ZERO_COORDINATION, 0))
        for policy_name, iterations in dadp_policies:
            training_started = perf_counter()
            trained = BayesianDADPPolicy.train(
                case.project,
                state_grid_points=settings.dadp_state_grid_points,
                action_grid_points=settings.dadp_action_grid_points,
                coordination_iterations=iterations,
                observation_std_fraction=case.belief_std_fraction,
            )
            training_seconds = perf_counter() - training_started
            for scenario in case.project.scenarios:
                result = _evaluate_trained_dadp(
                    case,
                    trained,
                    scenario,
                    settings,
                    observation_paths[scenario.id],
                )
                exact_cost = reference_paths[scenario.id].total_cost
                dual_bound = trained.values.dual_lower_bounds.get(scenario.id)
                rows.append(_path_row(
                    case, scenario.id, probabilities[scenario.id], policy_name,
                    total_cost=result.costs.total,
                    exact_cost=exact_cost,
                    offline_seconds=training_seconds,
                    online_seconds=result.solver_runtime_seconds,
                    physical_residual=_maximum_physical_residual(case.project, result),
                    unserved=result.total_unserved_mwh,
                    coordination_residual=trained.values.maximum_balance_residual_mwh.get(scenario.id),
                    dual_lower_bound=dual_bound,
                    posterior_diagnostics=_posterior_diagnostics(result, scenario.id),
                    reference_policy=reference_policy,
                    matched_information_comparable=True,
                ))

        if settings.include_operational_baselines:
            rows.extend(_operational_baseline_rows(case, exact_paths, probabilities, settings))

    summaries = tuple(_summarize_results(rows, policy) for policy in _policy_order(rows))
    acceptance = _assess_acceptance(rows)
    return ValidationReport(
        settings=settings,
        cases=tuple(case_metadata),
        path_results=tuple(rows),
        summaries=summaries,
        stratum_summaries=_summarize_strata(rows, case_metadata),
        acceptance=acceptance,
    )


def run_benchmark_convergence(
    cases: Iterable[ValidationCase],
    grid_points: Iterable[int] = (9, 17, 25),
) -> BenchmarkConvergenceReport:
    """Measure finite-grid joint-DP sensitivity on selected representative cases."""
    case_list = tuple(cases)
    grids = tuple(grid_points)
    if not case_list:
        raise ValueError("at least one benchmark convergence case is required")
    if not grids or any(points < 2 for points in grids):
        raise ValueError("benchmark grid points must contain values of at least two")
    if tuple(sorted(set(grids))) != grids:
        raise ValueError("benchmark grid points must be unique and increasing")

    points: list[BenchmarkConvergencePoint] = []
    for case in case_list:
        previous: float | None = None
        for state_grid_points in grids:
            started = perf_counter()
            benchmark = TwoAssetJointDPBenchmark(
                case.project, state_grid_points=state_grid_points
            )
            expected_cost = benchmark.optimal_expected_cost
            path_costs = {
                scenario.id: benchmark.evaluate_path(scenario.id).total_cost
                for scenario in case.project.scenarios
            }
            runtime = perf_counter() - started
            change = None if previous is None else expected_cost - previous
            relative_change = (
                None
                if change is None
                else 100.0 * change / max(abs(previous), 1.0)
            )
            points.append(BenchmarkConvergencePoint(
                case_id=case.case_id,
                seed=case.seed,
                state_grid_points=state_grid_points,
                optimal_expected_cost_eur=expected_cost,
                change_from_previous_eur=change,
                relative_change_from_previous_percent=relative_change,
                runtime_seconds=runtime,
                path_costs_eur=path_costs,
            ))
            previous = expected_cost
    return BenchmarkConvergenceReport(grid_points=grids, points=tuple(points))


def _validation_project(
    *,
    case_id: str,
    horizon_periods: int,
    future_demand: float,
    reservoir_efficiency: float,
    battery_efficiency: float,
    stress_probability: float,
    stress_price_multiplier: float,
    grid_import_capacity: float | None,
    stress_grid_availability: float,
    leading_indicator: float,
    second_period_price: float,
) -> EnergyProject:
    periods = horizon_periods
    demand = [5.0] * periods
    demand[-1] = future_demand
    import_prices = [20.0] * periods
    intermediate_high_price = max(35.0, second_period_price + 10.0)
    for period in range(1, periods - 1):
        import_prices[period] = (
            second_period_price if period % 2 else intermediate_high_price
        )
    stress_demand_multiplier = [1.0] * periods
    stress_demand_multiplier[0] = leading_indicator
    stress_price_multiplier_profile = [1.0] * periods
    stress_price_multiplier_profile[-1] = stress_price_multiplier
    stress_availability = (
        None
        if grid_import_capacity is None
        else [1.0] * (periods - 1) + [stress_grid_availability]
    )
    return EnergyProject(
        id=f"dadp-validation-{case_id}",
        name=f"Bayesian DADP validation {case_id}",
        description="Seeded research-only two-storage validation case.",
        # Keep every field of a seeded research case reproducible.  The
        # default project timestamp is the current time, which made otherwise
        # identical cases compare differently on platforms with fine clocks.
        created_at=datetime(2026, 1, 1),
        number_of_periods=periods,
        interval_hours=1.0,
        currency="EUR",
        storages=[
            StorageAsset(
                id="reservoir", name="Reservoir", energy_capacity_mwh=8.0,
                initial_energy_mwh=0.0, terminal_energy_minimum_mwh=0.0,
                maximum_charge_power_mw=12.0, maximum_discharge_power_mw=12.0,
                charge_efficiency=reservoir_efficiency,
                discharge_efficiency=reservoir_efficiency,
                variable_charge_cost_per_mwh=0.25,
                variable_discharge_cost_per_mwh=0.25,
            ),
            StorageAsset(
                id="battery", name="Battery", energy_capacity_mwh=4.0,
                initial_energy_mwh=0.0, terminal_energy_minimum_mwh=0.0,
                maximum_charge_power_mw=6.0, maximum_discharge_power_mw=6.0,
                charge_efficiency=battery_efficiency,
                discharge_efficiency=battery_efficiency,
                variable_charge_cost_per_mwh=1.0,
                variable_discharge_cost_per_mwh=1.0,
            ),
        ],
        demand_mwh=demand,
        renewable_generation_mwh=[0.0] * periods,
        grid_import_price_per_mwh=import_prices,
        grid_export_price_per_mwh=[0.0] * periods,
        grid_import_capacity_mw=grid_import_capacity,
        grid_export_capacity_mw=0.0,
        shortage_penalty_per_mwh=1000.0,
        terminal_energy_value_per_mwh=0.0,
        scenarios=[
            EnergyScenario(
                id="normal", name="Normal", probability=1.0 - stress_probability,
                demand_multiplier=[1.0] * periods,
                renewable_multiplier=[1.0] * periods,
                price_multiplier=[1.0] * periods,
                natural_inflow_mwh=[0.0] * periods,
            ),
            EnergyScenario(
                id="stress", name="Stress", probability=stress_probability,
                demand_multiplier=stress_demand_multiplier,
                renewable_multiplier=[1.0] * periods,
                price_multiplier=stress_price_multiplier_profile,
                grid_export_availability=[1.0] * periods,
                natural_inflow_mwh=[0.0] * periods,
                **(
                    {"grid_import_availability": stress_availability}
                    if stress_availability is not None
                    else {}
                ),
            ),
        ],
    )


def _benchmark_paths(case: ValidationCase, state_grid_points: int):
    started = perf_counter()
    benchmark = TwoAssetJointDPBenchmark(
        case.project, state_grid_points=state_grid_points
    )
    _ = benchmark.optimal_expected_cost
    offline_seconds = perf_counter() - started
    paths = {}
    online_seconds = {}
    for scenario in case.project.scenarios:
        started = perf_counter()
        paths[scenario.id] = benchmark.evaluate_path(scenario.id)
        online_seconds[scenario.id] = perf_counter() - started
    return paths, offline_seconds, online_seconds


def _matched_information_benchmark_paths(
    case: ValidationCase,
    state_grid_points: int,
    quadrature_points: int,
    observation_paths: dict[str, tuple[JointDPObservation, ...]],
):
    started = perf_counter()
    benchmark = NoisyTwoAssetJointDPBenchmark(
        case.project,
        state_grid_points=state_grid_points,
        observation_noise_std_fraction=case.observation_noise_std_fraction,
        belief_std_fraction=case.belief_std_fraction,
        quadrature_points=quadrature_points,
    )
    _ = benchmark.optimal_expected_cost
    offline_seconds = perf_counter() - started
    paths = {}
    online_seconds = {}
    for scenario in case.project.scenarios:
        started = perf_counter()
        paths[scenario.id] = benchmark.evaluate_path(
            scenario.id, observation_paths[scenario.id]
        )
        online_seconds[scenario.id] = perf_counter() - started
    return paths, offline_seconds, online_seconds


def _case_strata(case: ValidationCase) -> dict[str, str]:
    grid_capacity = case.parameters["grid_import_capacity_mw"]
    grid_availability = float(case.parameters["stress_grid_availability"])
    grid_regime = (
        "unlimited"
        if grid_capacity is None
        else "derated" if grid_availability < 1.0 else "rated"
    )
    ratio = (
        float(case.parameters["future_demand_mwh"])
        / float(case.parameters["combined_storage_capacity_mwh"])
    )
    return {
        "horizon_periods": str(case.project.number_of_periods),
        "grid_regime": grid_regime,
        "demand_to_storage_ratio": f"{ratio:.3f}",
        "observation_noise_std_fraction": (
            f"{case.observation_noise_std_fraction:.2f}"
        ),
        "stress_probability": f"{float(case.parameters['stress_probability']):.2f}",
    }


def _evaluate_trained_dadp(
    case: ValidationCase,
    trained: BayesianDADPPolicy,
    scenario: EnergyScenario,
    settings: ValidationSettings,
    observations: tuple[JointDPObservation, ...],
) -> EnergySimulationPolicyResult:
    policy = BayesianDADPPolicy(
        project=case.project,
        values=trained.values,
        probabilities=normalized_probabilities(case.project),
        observation_std_fraction=case.belief_std_fraction,
    )
    energies = {storage.id: storage.initial_energy_mwh for storage in case.project.storages}
    steps = []
    for period in range(case.project.number_of_periods):
        probabilities_used = dict(policy.probabilities)
        solution = policy.solve_period(
            period, energies, time_limit_seconds=settings.time_limit_seconds
        )
        planned = solution.periods[0]
        step = _execute_realized_step(
            project=case.project,
            scenario=scenario,
            period=period,
            stored_energies=energies,
            planned_charge_power_mw={
                item.storage_id: item.charge_power_mw for item in planned.storage_dispatches
            },
            planned_discharge_power_mw={
                item.storage_id: item.discharge_power_mw for item in planned.storage_dispatches
            },
            solve_status=solution.status,
            solver_runtime_seconds=solution.solver_runtime_seconds,
            scenario_probabilities=probabilities_used,
        )
        steps.append(step)
        energies = {item.storage_id: item.stored_energy_end_mwh for item in step.storage_steps}
        observation = observations[period]
        policy.observe(
            period,
            demand_mwh=observation.demand_mwh,
            renewable_mwh=observation.renewable_mwh,
            import_price_per_mwh=observation.import_price_per_mwh,
            inflow_mwh_by_storage=observation.inflow_map,
        )
    return summarize_simulated_policy(
        case.project, EnergyPlanningMode.bayesian_dadp, steps, energies
    )


def _observation_path(
    case: ValidationCase,
    scenario: EnergyScenario,
) -> tuple[JointDPObservation, ...]:
    """Generate the single noisy path consumed by both adaptive policies."""
    noise = random.Random(f"{case.seed}:{scenario.id}:observations")
    observations = []
    for period in range(case.project.number_of_periods):
        observations.append(JointDPObservation(
            demand_mwh=_noisy_observation(
                noise,
                case.project.demand_mwh[period] * scenario.demand_multiplier[period],
                case.project.demand_mwh[period],
                case.observation_noise_std_fraction,
            ),
            renewable_mwh=_noisy_observation(
                noise,
                case.project.renewable_generation_mwh[period]
                * scenario.renewable_multiplier[period],
                case.project.renewable_generation_mwh[period],
                case.observation_noise_std_fraction,
            ),
            import_price_per_mwh=_noisy_observation(
                noise,
                case.project.grid_import_price_per_mwh[period]
                * scenario.price_multiplier[period],
                case.project.grid_import_price_per_mwh[period],
                case.observation_noise_std_fraction,
            ),
            inflow_mwh_by_storage=tuple(
                (
                    storage.id,
                    _noisy_observation(
                        noise,
                        _scenario_inflow(case.project, scenario, index, period),
                        _scenario_inflow(case.project, scenario, index, period),
                        case.observation_noise_std_fraction,
                    ),
                )
                for index, storage in enumerate(case.project.storages)
            ),
        ))
    return tuple(observations)


def _scenario_inflow(
    project: EnergyProject,
    scenario: EnergyScenario,
    storage_index: int,
    period: int,
) -> float:
    storage = project.storages[storage_index]
    values = scenario.natural_inflow_mwh_by_storage.get(
        storage.id,
        scenario.natural_inflow_mwh
        if storage_index == 0
        else [0.0] * project.number_of_periods,
    )
    return values[period]


def _noisy_observation(
    rng: random.Random,
    realized: float,
    base: float,
    noise_std_fraction: float,
) -> float:
    if noise_std_fraction <= 0:
        return realized
    sigma = noise_std_fraction * max(abs(base), 1.0)
    return max(0.0, realized + rng.gauss(0.0, sigma))


def _operational_baseline_rows(case, exact_paths, probabilities, settings):
    rows = []
    for scenario in case.project.scenarios:
        result = simulate(case.project, EnergySimulationRequest(
            policies=[EnergyPlanningMode.deterministic, EnergyPlanningMode.stochastic],
            realized_scenario_id=scenario.id,
            horizon_periods=case.project.number_of_periods,
            lookahead_periods=case.project.number_of_periods,
            commitment_periods=1,
            time_limit_seconds=settings.time_limit_seconds,
        ))
        by_mode = {item.planning_mode: item for item in result.policy_results}
        for mode, name in (
            (EnergyPlanningMode.deterministic, DETERMINISTIC_ROLLING),
            (EnergyPlanningMode.stochastic, STOCHASTIC_ROLLING),
        ):
            policy = by_mode[mode]
            rows.append(_path_row(
                case, scenario.id, probabilities[scenario.id], name,
                total_cost=policy.costs.total,
                exact_cost=exact_paths[scenario.id].total_cost,
                offline_seconds=0.0,
                online_seconds=policy.solver_runtime_seconds,
                physical_residual=_maximum_physical_residual(case.project, policy),
                unserved=policy.total_unserved_mwh,
            ))
    return rows


def _path_row(
    case: ValidationCase,
    scenario_id: str,
    scenario_probability: float,
    policy: str,
    *,
    total_cost: float,
    exact_cost: float,
    offline_seconds: float,
    online_seconds: float,
    physical_residual: float,
    unserved: float,
    coordination_residual: float | None = None,
    dual_lower_bound: float | None = None,
    posterior_diagnostics: tuple[float, float, float] | None = None,
    reference_policy: str = JOINT_DP,
    matched_information_comparable: bool = False,
) -> PathValidationResult:
    gap = total_cost - exact_cost
    denominator = max(abs(exact_cost), 1.0)
    return PathValidationResult(
        case_id=case.case_id,
        seed=case.seed,
        scenario_id=scenario_id,
        scenario_probability=scenario_probability,
        policy=policy,
        total_cost_eur=total_cost,
        exact_cost_eur=exact_cost,
        cost_gap_eur=gap,
        signed_gap_percent=100.0 * gap / denominator,
        excess_cost_percent=100.0 * max(0.0, gap) / denominator,
        offline_training_seconds=offline_seconds,
        online_solver_seconds=online_seconds,
        maximum_physical_residual_mwh=physical_residual,
        total_unserved_mwh=unserved,
        observation_noise_std_fraction=case.observation_noise_std_fraction,
        exact_information_comparable=case.observation_noise_std_fraction == 0.0,
        matched_information_comparable=matched_information_comparable,
        reference_policy=reference_policy,
        final_true_scenario_probability=(
            posterior_diagnostics[0] if posterior_diagnostics else None
        ),
        mean_posterior_brier_score=(
            posterior_diagnostics[1] if posterior_diagnostics else None
        ),
        mean_posterior_log_loss=(
            posterior_diagnostics[2] if posterior_diagnostics else None
        ),
        coordination_balance_residual_mwh=coordination_residual,
        dual_lower_bound_eur=dual_lower_bound,
        exact_to_dual_bound_gap_eur=(
            None
            if dual_lower_bound is None or case.observation_noise_std_fraction > 0
            else exact_cost - dual_lower_bound
        ),
    )


def _posterior_diagnostics(
    result: EnergySimulationPolicyResult,
    realized_scenario_id: str,
) -> tuple[float, float, float] | None:
    post_update = [
        step.scenario_probabilities for step in result.steps[1:]
        if step.scenario_probabilities
    ]
    if not post_update:
        return None
    brier_scores = []
    log_losses = []
    for probabilities in post_update:
        brier_scores.append(sum(
            (
                probability
                - (1.0 if scenario_id == realized_scenario_id else 0.0)
            ) ** 2
            for scenario_id, probability in probabilities.items()
        ))
        log_losses.append(-log(max(probabilities[realized_scenario_id], 1e-300)))
    return (
        post_update[-1][realized_scenario_id],
        _mean(brier_scores),
        _mean(log_losses),
    )


def _maximum_physical_residual(
    project: EnergyProject,
    result: EnergySimulationPolicyResult,
) -> float:
    storage_by_id = {storage.id: storage for storage in project.storages}
    residuals = [0.0]
    for step in result.steps:
        storage_balance = 0.0
        for item in step.storage_steps:
            storage = storage_by_id[item.storage_id]
            expected_end = (
                item.stored_energy_start_mwh
                + storage.charge_efficiency * item.applied_charge_power_mw * project.interval_hours
                - item.applied_discharge_power_mw * project.interval_hours / storage.discharge_efficiency
                + item.realized_inflow_mwh
                - item.spilled_inflow_mwh
            )
            storage_balance = max(storage_balance, abs(item.stored_energy_end_mwh - expected_end))
            storage_balance = max(
                storage_balance,
                max(0.0, storage.minimum_energy_mwh - item.stored_energy_end_mwh),
                max(0.0, item.stored_energy_end_mwh - storage.energy_capacity_mwh),
                max(0.0, item.applied_charge_power_mw - storage.maximum_charge_power_mw),
                max(0.0, item.applied_discharge_power_mw - storage.maximum_discharge_power_mw),
                min(item.applied_charge_power_mw, item.applied_discharge_power_mw),
            )
        bus_balance = abs(
            step.realized_renewable_mwh
            - step.renewable_curtailment_mwh
            + step.applied_discharge_power_mw * project.interval_hours
            + step.grid_import_mwh
            + step.unserved_energy_mwh
            - step.realized_demand_mwh
            - step.applied_charge_power_mw * project.interval_hours
            - step.grid_export_mwh
        )
        residuals.extend((storage_balance, bus_balance))
        if project.grid_import_capacity_mw is not None:
            residuals.append(max(
                0.0,
                step.grid_import_mwh
                - project.grid_import_capacity_mw
                * step.realized_grid_import_availability
                * project.interval_hours,
            ))
        if project.grid_export_capacity_mw is not None:
            residuals.append(max(
                0.0,
                step.grid_export_mwh
                - project.grid_export_capacity_mw
                * step.realized_grid_export_availability
                * project.interval_hours,
            ))
    return max(residuals)


def _exact_unserved_energy(project, scenario, exact_path) -> float:
    total = 0.0
    hours = project.interval_hours
    for step in exact_path.steps:
        period = step.period
        demand = project.demand_mwh[period] * scenario.demand_multiplier[period]
        renewable = (
            project.renewable_generation_mwh[period]
            * scenario.renewable_multiplier[period]
        )
        charge = sum(action.charge_power_mw for action in step.actions) * hours
        discharge = sum(action.discharge_power_mw for action in step.actions) * hours
        availability = (
            scenario.grid_import_availability[period]
            if scenario.grid_import_availability
            else project.grid_import_availability[period]
        )
        import_limit = (
            float("inf")
            if project.grid_import_capacity_mw is None
            else project.grid_import_capacity_mw * availability * hours
        )
        total += max(0.0, demand + charge - renewable - discharge - import_limit)
    return total


def _policy_order(rows: list[PathValidationResult]) -> tuple[str, ...]:
    preferred = (
        JOINT_DP, JOINT_DP_MATCHED_INFORMATION,
        DADP_COORDINATED, DADP_ZERO_COORDINATION,
        STOCHASTIC_ROLLING, DETERMINISTIC_ROLLING,
    )
    present = {row.policy for row in rows}
    return tuple(policy for policy in preferred if policy in present)


def _summarize_results(
    rows: list[PathValidationResult], policy: str
) -> PolicyValidationSummary:
    selected = [row for row in rows if row.policy == policy]
    case_ids = sorted({row.case_id for row in selected})
    expected_costs = []
    expected_gaps = []
    expected_excess = []
    for case_id in case_ids:
        case_rows = [row for row in selected if row.case_id == case_id]
        probability_total = sum(row.scenario_probability for row in case_rows)
        expected_costs.append(sum(
            row.scenario_probability * row.total_cost_eur for row in case_rows
        ) / probability_total)
        expected_gaps.append(sum(
            row.scenario_probability * row.cost_gap_eur for row in case_rows
        ) / probability_total)
        expected_excess.append(sum(
            row.scenario_probability * row.excess_cost_percent for row in case_rows
        ) / probability_total)
    mean_excess = _mean(expected_excess)
    half_width = 0.0 if len(expected_excess) < 2 else 1.96 * stdev(expected_excess) / sqrt(len(expected_excess))
    coordination = [
        row.coordination_balance_residual_mwh for row in selected
        if row.coordination_balance_residual_mwh is not None
    ]
    offline_by_case = []
    for case_id in case_ids:
        case_values = {
            row.offline_training_seconds for row in selected if row.case_id == case_id
        }
        offline_by_case.append(max(case_values, default=0.0))
    path_excess = sorted(row.excess_cost_percent for row in selected)
    posterior_rows = [
        row for row in selected if row.final_true_scenario_probability is not None
    ]
    return PolicyValidationSummary(
        policy=policy,
        case_count=len(case_ids),
        path_count=len(selected),
        mean_expected_cost_eur=_mean(expected_costs),
        mean_expected_gap_eur=_mean(expected_gaps),
        mean_expected_excess_percent=mean_excess,
        confidence_interval_95_low_percent=mean_excess - half_width,
        confidence_interval_95_high_percent=mean_excess + half_width,
        median_path_excess_percent=median(path_excess),
        percentile_95_path_excess_percent=_percentile(path_excess, 0.95),
        maximum_physical_residual_mwh=max(
            row.maximum_physical_residual_mwh for row in selected
        ),
        maximum_coordination_balance_residual_mwh=(
            max(coordination) if coordination else None
        ),
        mean_offline_training_seconds=_mean(offline_by_case),
        mean_online_solver_seconds=_mean([
            row.online_solver_seconds for row in selected
        ]),
        mean_final_true_scenario_probability=(
            _mean([row.final_true_scenario_probability for row in posterior_rows])
            if posterior_rows else None
        ),
        mean_posterior_brier_score=(
            _mean([row.mean_posterior_brier_score for row in posterior_rows])
            if posterior_rows else None
        ),
        mean_posterior_log_loss=(
            _mean([row.mean_posterior_log_loss for row in posterior_rows])
            if posterior_rows else None
        ),
    )


def _summarize_strata(
    rows: list[PathValidationResult],
    case_metadata: list[dict[str, Any]],
) -> tuple[StratumValidationSummary, ...]:
    """Summarize coordinated DADP by each configured validation stratum."""
    strata_by_case = {
        item["case_id"]: item["strata"] for item in case_metadata
    }
    dimensions = sorted({
        dimension
        for strata in strata_by_case.values()
        for dimension in strata
    })
    summaries = []
    for dimension in dimensions:
        values = sorted({strata[dimension] for strata in strata_by_case.values()})
        for value in values:
            case_ids = {
                case_id
                for case_id, strata in strata_by_case.items()
                if strata[dimension] == value
            }
            selected = [
                row for row in rows
                if row.policy == DADP_COORDINATED and row.case_id in case_ids
            ]
            expected_excess = []
            for case_id in sorted(case_ids):
                case_rows = [row for row in selected if row.case_id == case_id]
                probability_total = sum(row.scenario_probability for row in case_rows)
                if probability_total:
                    expected_excess.append(sum(
                        row.scenario_probability * row.excess_cost_percent
                        for row in case_rows
                    ) / probability_total)
            path_excess = sorted(row.excess_cost_percent for row in selected)
            posterior_rows = [
                row for row in selected
                if row.final_true_scenario_probability is not None
            ]
            summaries.append(StratumValidationSummary(
                dimension=dimension,
                value=value,
                case_count=len(case_ids),
                path_count=len(selected),
                mean_expected_excess_percent=_mean(expected_excess),
                median_path_excess_percent=median(path_excess),
                percentile_95_path_excess_percent=_percentile(path_excess, 0.95),
                maximum_physical_residual_mwh=max(
                    row.maximum_physical_residual_mwh for row in selected
                ),
                mean_final_true_scenario_probability=_mean([
                    row.final_true_scenario_probability for row in posterior_rows
                ]),
                mean_posterior_brier_score=_mean([
                    row.mean_posterior_brier_score for row in posterior_rows
                ]),
            ))
    return tuple(summaries)


def _assess_acceptance(rows: list[PathValidationResult]) -> AcceptanceAssessment:
    candidates = [
        row for row in rows
        if row.policy == DADP_COORDINATED and row.matched_information_comparable
    ]
    basis = "all paths compared with a centralized benchmark using matched observations"
    if not candidates:
        candidates = [row for row in rows if row.policy == DADP_COORDINATED]
        basis = "all coordinated DADP paths; no matched-information references were supplied"
    excess = sorted(row.excess_cost_percent for row in candidates)
    median_gap = median(excess)
    p95_gap = _percentile(excess, 0.95)
    residual = max(row.maximum_physical_residual_mwh for row in candidates)
    median_target = 2.0
    p95_target = 5.0
    residual_tolerance = 1e-6
    return AcceptanceAssessment(
        policy=DADP_COORDINATED,
        comparable_path_count=len(candidates),
        median_excess_percent=median_gap,
        percentile_95_excess_percent=p95_gap,
        maximum_physical_residual_mwh=residual,
        median_target_percent=median_target,
        percentile_95_target_percent=p95_target,
        residual_tolerance_mwh=residual_tolerance,
        passed=(
            median_gap <= median_target
            and p95_gap <= p95_target
            and residual <= residual_tolerance
        ),
        basis=basis,
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _percentile(sorted_values: list[float], quantile: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] + fraction * (sorted_values[upper] - sorted_values[lower])
