"""Controlled robustness sweep for the long-duration Bayesian-DADP case."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import sqrt
from statistics import mean, median, stdev
from typing import Any, Iterable

from .portfolio_scaling import (
    BAYESIAN_STOCHASTIC_ROLLING,
    PortfolioScalingReport,
    PortfolioScalingSettings,
    generate_long_duration_scarcity_cases,
    run_portfolio_scaling,
)
from .validation import DADP_COORDINATED


@dataclass(frozen=True)
class DADPRobustnessExperiment:
    name: str
    description: str
    case_parameters: dict[str, Any]
    rolling_lookahead_periods: int = 6


@dataclass(frozen=True)
class DADPRobustnessResult:
    experiment: str
    description: str
    seed_count: int
    rolling_lookahead_periods: int
    dadp_expected_cost_eur: float
    bayesian_rolling_expected_cost_eur: float
    dadp_savings_percent: float
    dadp_expected_unserved_mwh: float
    bayesian_rolling_expected_unserved_mwh: float
    dadp_pre_visibility_energy_mwh: float | None
    bayesian_rolling_pre_visibility_energy_mwh: float | None
    dadp_dual_gap_percent: float | None
    maximum_physical_residual_mwh: float
    dadp_training_seconds: float
    dadp_online_seconds: float
    bayesian_rolling_online_seconds: float
    outcome: str


@dataclass(frozen=True)
class DADPRobustnessAggregate:
    experiment: str
    description: str
    seeds: tuple[int, ...]
    seed_count: int
    mean_dadp_expected_cost_eur: float
    mean_bayesian_rolling_expected_cost_eur: float
    mean_dadp_savings_percent: float
    median_dadp_savings_percent: float
    savings_95_percent_ci_low: float
    savings_95_percent_ci_high: float
    minimum_dadp_savings_percent: float
    maximum_dadp_savings_percent: float
    mean_dadp_expected_unserved_mwh: float
    mean_bayesian_rolling_expected_unserved_mwh: float
    maximum_unserved_difference_mwh: float
    maximum_dual_gap_percent: float | None
    maximum_physical_residual_mwh: float
    mean_dadp_training_seconds: float
    mean_dadp_online_seconds: float
    mean_bayesian_rolling_online_seconds: float
    acceptance_passed: bool


FIRST_BATCH_EXPERIMENTS = (
    DADPRobustnessExperiment(
        "baseline",
        "Original 12-period derating, 30% stress prior, and six-period lookahead.",
        {},
    ),
    DADPRobustnessExperiment(
        "mild_scarcity",
        "Grid availability falls to 45% instead of 30%.",
        {"stress_grid_availability": 0.45},
    ),
    DADPRobustnessExperiment(
        "low_stress_prior",
        "Stress prior falls from 30% to 10%.",
        {"stress_probability": 0.10},
    ),
    DADPRobustnessExperiment(
        "weak_signal",
        "Scenario signal is halved and observation noise is doubled.",
        {"signal_multiplier": 1.075, "observation_noise_std_fraction": 0.10},
    ),
)


FULL_EXPERIMENTS = FIRST_BATCH_EXPERIMENTS + (
    DADPRobustnessExperiment(
        "severe_scarcity",
        "Grid availability falls to 20%.",
        {"stress_grid_availability": 0.20},
    ),
    DADPRobustnessExperiment(
        "high_stress_prior",
        "Stress prior rises from 30% to 50%.",
        {"stress_probability": 0.50},
    ),
    DADPRobustnessExperiment(
        "short_scarcity",
        "Scarcity lasts six periods instead of twelve.",
        {"scarcity_duration_periods": 6},
    ),
    DADPRobustnessExperiment(
        "small_reservoir",
        "Long-duration reservoir capacity falls from 36 to 24 MWh.",
        {"reservoir_capacity_mwh": 24.0},
    ),
    DADPRobustnessExperiment(
        "slow_reservoir",
        "Reservoir charge power falls from 1.5 to 1.0 MW.",
        {"reservoir_charge_power_mw": 1.0},
    ),
    DADPRobustnessExperiment(
        "lookahead_3",
        "Bayesian rolling lookahead is shortened to three periods.",
        {},
        rolling_lookahead_periods=3,
    ),
    DADPRobustnessExperiment(
        "lookahead_12",
        "Bayesian rolling lookahead is doubled from six to twelve periods.",
        {},
        rolling_lookahead_periods=12,
    ),
)


def run_dadp_robustness(
    seeds: Iterable[int],
    experiments: Iterable[DADPRobustnessExperiment] = FIRST_BATCH_EXPERIMENTS,
    settings: PortfolioScalingSettings | None = None,
) -> tuple[tuple[DADPRobustnessResult, PortfolioScalingReport], ...]:
    """Run each controlled experiment and retain its detailed benchmark report."""
    seed_list = tuple(seeds)
    if not seed_list:
        raise ValueError("at least one seed is required")
    base_settings = settings or PortfolioScalingSettings(asset_counts=(3,))
    outputs = []
    for experiment in experiments:
        cases = generate_long_duration_scarcity_cases(
            seed_list,
            case_label=experiment.name,
            **experiment.case_parameters,
        )
        experiment_settings = replace(
            base_settings,
            rolling_lookahead_periods=experiment.rolling_lookahead_periods,
        )
        report = run_portfolio_scaling(cases, experiment_settings)
        outputs.append((_summarize_experiment(experiment, report), report))
    return tuple(outputs)


def robustness_to_dict(
    outputs: Iterable[tuple[DADPRobustnessResult, PortfolioScalingReport]],
) -> dict[str, Any]:
    materialized = tuple(outputs)
    return {
        "success_rule": (
            "material if DADP is at least 5% cheaper than Bayesian rolling and "
            "does not increase expected unserved energy"
        ),
        "results": [asdict(summary) for summary, _ in materialized],
        "detailed_reports": [report.to_dict() for _, report in materialized],
    }


def aggregate_dadp_robustness(
    seed_results: Iterable[tuple[int, DADPRobustnessResult]],
) -> tuple[DADPRobustnessAggregate, ...]:
    """Aggregate checkpointed seed results with explicit acceptance gates."""
    grouped: dict[str, list[tuple[int, DADPRobustnessResult]]] = {}
    for seed, result in seed_results:
        grouped.setdefault(result.experiment, []).append((seed, result))
    aggregates = []
    for experiment, entries in grouped.items():
        ordered = sorted(entries, key=lambda item: item[0])
        results = [item[1] for item in ordered]
        savings = [item.dadp_savings_percent for item in results]
        average_savings = mean(savings)
        half_width = (
            _student_t_95(len(savings) - 1) * stdev(savings) / sqrt(len(savings))
            if len(savings) > 1
            else 0.0
        )
        unserved_differences = [
            item.dadp_expected_unserved_mwh
            - item.bayesian_rolling_expected_unserved_mwh
            for item in results
        ]
        dual_gaps = [
            item.dadp_dual_gap_percent
            for item in results
            if item.dadp_dual_gap_percent is not None
        ]
        maximum_dual_gap = max(dual_gaps) if dual_gaps else None
        physical_residual = max(
            item.maximum_physical_residual_mwh for item in results
        )
        acceptance_passed = (
            median(savings) >= 5.0
            and min(savings) >= -1.0
            and max(unserved_differences) <= 1e-6
            and physical_residual <= 1e-8
            and (maximum_dual_gap is None or maximum_dual_gap <= 5.0)
        )
        aggregates.append(DADPRobustnessAggregate(
            experiment=experiment,
            description=results[0].description,
            seeds=tuple(item[0] for item in ordered),
            seed_count=len(results),
            mean_dadp_expected_cost_eur=mean(
                item.dadp_expected_cost_eur for item in results
            ),
            mean_bayesian_rolling_expected_cost_eur=mean(
                item.bayesian_rolling_expected_cost_eur for item in results
            ),
            mean_dadp_savings_percent=average_savings,
            median_dadp_savings_percent=median(savings),
            savings_95_percent_ci_low=average_savings - half_width,
            savings_95_percent_ci_high=average_savings + half_width,
            minimum_dadp_savings_percent=min(savings),
            maximum_dadp_savings_percent=max(savings),
            mean_dadp_expected_unserved_mwh=mean(
                item.dadp_expected_unserved_mwh for item in results
            ),
            mean_bayesian_rolling_expected_unserved_mwh=mean(
                item.bayesian_rolling_expected_unserved_mwh for item in results
            ),
            maximum_unserved_difference_mwh=max(unserved_differences),
            maximum_dual_gap_percent=maximum_dual_gap,
            maximum_physical_residual_mwh=physical_residual,
            mean_dadp_training_seconds=mean(
                item.dadp_training_seconds for item in results
            ),
            mean_dadp_online_seconds=mean(
                item.dadp_online_seconds for item in results
            ),
            mean_bayesian_rolling_online_seconds=mean(
                item.bayesian_rolling_online_seconds for item in results
            ),
            acceptance_passed=acceptance_passed,
        ))
    return tuple(sorted(aggregates, key=lambda item: item.experiment))


def _student_t_95(degrees_of_freedom: int) -> float:
    """Return the two-sided 95% Student-t critical value."""
    critical_values = (
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
        2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120,
        2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
        2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
    )
    if degrees_of_freedom <= 0:
        return 0.0
    if degrees_of_freedom <= len(critical_values):
        return critical_values[degrees_of_freedom - 1]
    return 1.96


def _summarize_experiment(
    experiment: DADPRobustnessExperiment,
    report: PortfolioScalingReport,
) -> DADPRobustnessResult:
    summaries = {item.policy: item for item in report.summaries}
    dadp = summaries[DADP_COORDINATED]
    rolling = summaries[BAYESIAN_STOCHASTIC_ROLLING]
    savings = 100.0 * (
        rolling.mean_expected_cost_eur - dadp.mean_expected_cost_eur
    ) / max(abs(rolling.mean_expected_cost_eur), 1.0)
    reliability_ok = (
        dadp.mean_expected_unserved_mwh
        <= rolling.mean_expected_unserved_mwh + 1e-6
    )
    if savings >= 5.0 and reliability_ok:
        outcome = "material_dadp_advantage"
    elif savings >= -1.0 and reliability_ok:
        outcome = "comparable_no_material_advantage"
    else:
        outcome = "dadp_not_supported"
    return DADPRobustnessResult(
        experiment=experiment.name,
        description=experiment.description,
        seed_count=dadp.case_count,
        rolling_lookahead_periods=experiment.rolling_lookahead_periods,
        dadp_expected_cost_eur=dadp.mean_expected_cost_eur,
        bayesian_rolling_expected_cost_eur=rolling.mean_expected_cost_eur,
        dadp_savings_percent=savings,
        dadp_expected_unserved_mwh=dadp.mean_expected_unserved_mwh,
        bayesian_rolling_expected_unserved_mwh=rolling.mean_expected_unserved_mwh,
        dadp_pre_visibility_energy_mwh=(
            dadp.mean_expected_energy_before_scarcity_visible_mwh
        ),
        bayesian_rolling_pre_visibility_energy_mwh=(
            rolling.mean_expected_energy_before_scarcity_visible_mwh
        ),
        dadp_dual_gap_percent=(
            dadp.mean_expected_cost_to_dual_bound_gap_percent
        ),
        maximum_physical_residual_mwh=max(
            dadp.maximum_physical_residual_mwh,
            rolling.maximum_physical_residual_mwh,
        ),
        dadp_training_seconds=dadp.mean_offline_training_seconds,
        dadp_online_seconds=dadp.mean_online_solver_seconds,
        bayesian_rolling_online_seconds=rolling.mean_online_solver_seconds,
        outcome=outcome,
    )
