import json

import numpy as np
import pytest

from app.modules.energy_storage.optimization.dadp.coordination import (
    _best_transition,
    learn_coordination,
)
from app.modules.energy_storage.optimization.dadp.value_functions import (
    train_value_library,
)
from app.modules.energy_storage.optimization.dadp.scarcity_cuts import (
    _RelaxedRecourseSolver,
    _solve_relaxed_recourse,
)
from app.modules.energy_storage.optimization.benchmarks.joint_dp import (
    MultiAssetJointDPBenchmark,
)
from app.modules.energy_storage.optimization.benchmarks.portfolio_scaling import (
    BAYESIAN_STOCHASTIC_ROLLING,
    PortfolioScalingSettings,
    PortfolioScalingReport,
    combine_portfolio_scaling_reports,
    generate_long_duration_scarcity_cases,
    generate_portfolio_scaling_cases,
    run_portfolio_scaling,
)
from app.modules.energy_storage.optimization.benchmarks.dadp_robustness import (
    DADPRobustnessResult,
    FIRST_BATCH_EXPERIMENTS,
    FULL_EXPERIMENTS,
    aggregate_dadp_robustness,
)
from app.modules.energy_storage.optimization.benchmarks.validation import (
    DADP_COORDINATED,
    DADP_ZERO_COORDINATION,
    JOINT_DP,
    JOINT_DP_MATCHED_INFORMATION,
    ValidationSettings,
    generate_validation_cases,
    run_benchmark_convergence,
    run_validation,
)


def test_long_duration_case_places_scarcity_outside_rolling_window():
    case = generate_long_duration_scarcity_cases([4])[0]
    stress = next(
        scenario for scenario in case.project.scenarios
        if scenario.id == "stress"
    )

    assert case.project.number_of_periods == 48
    assert len(case.project.storages) == 3
    assert case.project.storages[0].maximum_charge_power_mw == 1.5
    assert case.parameters["scarcity_start_period"] == 36
    assert stress.grid_import_availability[:36] == [1.0] * 36
    assert stress.grid_import_availability[36:] == [0.30] * 12
    assert case.parameters["rolling_lookahead_periods"] == 6


def test_long_duration_case_parameters_support_controlled_robustness():
    case = generate_long_duration_scarcity_cases(
        [4],
        scarcity_duration_periods=6,
        stress_grid_availability=0.45,
        stress_probability=0.10,
        signal_multiplier=1.075,
        observation_noise_std_fraction=0.10,
        reservoir_capacity_mwh=24.0,
        reservoir_charge_power_mw=1.0,
        case_label="variant",
    )[0]
    normal, stress = case.project.scenarios

    assert case.case_id == "long-duration-scarcity-variant-seed-4"
    assert case.parameters["scarcity_start_period"] == 42
    assert case.parameters["scarcity_duration_periods"] == 6
    assert case.parameters["combined_storage_capacity_mwh"] == 42.0
    assert normal.probability == pytest.approx(0.90)
    assert stress.probability == pytest.approx(0.10)
    assert stress.grid_import_availability[42:] == [0.45] * 6
    assert stress.demand_multiplier[37] == pytest.approx(1.075)
    assert case.observation_noise_std_fraction == pytest.approx(0.10)
    assert case.belief_std_fraction == pytest.approx(0.10)
    assert case.project.storages[0].energy_capacity_mwh == pytest.approx(24.0)
    assert case.project.storages[0].maximum_charge_power_mw == pytest.approx(1.0)


def test_long_duration_case_scales_physical_ratios_across_asset_counts():
    cases = generate_long_duration_scarcity_cases(
        [4], asset_counts=[3, 5, 10]
    )

    assert [len(case.project.storages) for case in cases] == [3, 5, 10]
    baseline = cases[0].project
    baseline_capacity = sum(
        storage.energy_capacity_mwh for storage in baseline.storages
    )
    baseline_charge_power = sum(
        storage.maximum_charge_power_mw for storage in baseline.storages
    )
    for case, asset_count in zip(cases, (3, 5, 10), strict=True):
        scale = asset_count / 3.0
        project = case.project
        assert case.parameters["storage_count"] == asset_count
        assert project.demand_mwh[0] == pytest.approx(
            baseline.demand_mwh[0] * scale
        )
        assert project.grid_import_capacity_mw == pytest.approx(
            baseline.grid_import_capacity_mw * scale
        )
        assert sum(
            storage.energy_capacity_mwh for storage in project.storages
        ) == pytest.approx(baseline_capacity * scale)
        assert sum(
            storage.maximum_charge_power_mw for storage in project.storages
        ) == pytest.approx(baseline_charge_power * scale)


def test_long_duration_heterogeneity_preserves_aggregate_capacity_and_power():
    proportional, heterogeneous = (
        generate_long_duration_scarcity_cases(
            [4], asset_counts=[10], heterogeneous_assets=value
        )[0]
        for value in (False, True)
    )

    assert heterogeneous.parameters["heterogeneous_assets"] is True
    assert sum(
        item.energy_capacity_mwh for item in heterogeneous.project.storages
    ) == pytest.approx(sum(
        item.energy_capacity_mwh for item in proportional.project.storages
    ))
    assert sum(
        item.maximum_charge_power_mw for item in heterogeneous.project.storages
    ) == pytest.approx(sum(
        item.maximum_charge_power_mw for item in proportional.project.storages
    ))
    reservoir_capacities = [
        item.energy_capacity_mwh
        for item in heterogeneous.project.storages
        if item.id.startswith("long-reservoir")
    ]
    assert len(set(reservoir_capacities)) > 1
    assert len({
        item.charge_efficiency for item in heterogeneous.project.storages
    }) > 3


def test_robustness_presets_are_one_at_a_time_and_include_boundaries():
    first_names = {item.name for item in FIRST_BATCH_EXPERIMENTS}
    full_names = {item.name for item in FULL_EXPERIMENTS}

    assert first_names == {
        "baseline", "mild_scarcity", "low_stress_prior", "weak_signal",
    }
    assert first_names < full_names
    assert {
        "severe_scarcity", "short_scarcity", "lookahead_3", "lookahead_12",
    } <= full_names


def test_robustness_aggregate_reports_confidence_worst_case_and_gate():
    results = []
    for seed, saving in enumerate((20.0, 25.0, 30.0)):
        rolling_cost = 100.0
        results.append((seed, DADPRobustnessResult(
            experiment="test",
            description="controlled test",
            seed_count=1,
            rolling_lookahead_periods=6,
            dadp_expected_cost_eur=rolling_cost * (1.0 - saving / 100.0),
            bayesian_rolling_expected_cost_eur=rolling_cost,
            dadp_savings_percent=saving,
            dadp_expected_unserved_mwh=0.0,
            bayesian_rolling_expected_unserved_mwh=1.0,
            dadp_pre_visibility_energy_mwh=2.0,
            bayesian_rolling_pre_visibility_energy_mwh=0.0,
            dadp_dual_gap_percent=2.0,
            maximum_physical_residual_mwh=1e-12,
            dadp_training_seconds=3.0,
            dadp_online_seconds=2.0,
            bayesian_rolling_online_seconds=1.0,
            outcome="material_dadp_advantage",
        )))

    (aggregate,) = aggregate_dadp_robustness(results)

    assert aggregate.seeds == (0, 1, 2)
    assert aggregate.mean_dadp_savings_percent == pytest.approx(25.0)
    assert aggregate.median_dadp_savings_percent == pytest.approx(25.0)
    assert aggregate.minimum_dadp_savings_percent == pytest.approx(20.0)
    assert aggregate.savings_95_percent_ci_low < 25.0
    assert aggregate.savings_95_percent_ci_high > 25.0
    assert aggregate.acceptance_passed is True


def test_asset_dp_can_charge_when_power_step_is_smaller_than_energy_grid_step():
    case = generate_long_duration_scarcity_cases([0])[0]
    storage = case.project.storages[0]
    grid = np.linspace(0.0, storage.energy_capacity_mwh, 9)

    _, next_energy, charge, _, _ = _best_transition(
        case.project,
        storage,
        period=0,
        energy=0.0,
        inflow=0.0,
        price=30.0,
        grid=grid,
        candidates=grid,
        continuation_values=-100.0 * grid,
    )

    assert grid[1] > storage.maximum_charge_power_mw
    assert charge == pytest.approx(storage.maximum_charge_power_mw)
    assert next_energy == pytest.approx(
        storage.charge_efficiency * storage.maximum_charge_power_mw
    )


def test_three_asset_joint_dp_and_portfolio_case_are_asset_generic():
    case = generate_portfolio_scaling_cases(
        [0], asset_counts=[3], horizon_periods=3
    )[0]

    assert len(case.project.storages) == 3
    assert case.parameters["storage_count"] == 3
    base_terminal_demand = generate_validation_cases([0])[0].project.demand_mwh[-1]
    assert case.project.demand_mwh[-1] > base_terminal_demand

    benchmark = MultiAssetJointDPBenchmark(
        case.project, state_grid_points=3
    )
    path = benchmark.evaluate_path("normal")

    assert len(path.final_energy_mwh_by_storage) == 3
    assert all(len(step.actions) == 3 for step in path.steps)
    assert benchmark.optimal_expected_cost < float("inf")


def test_coordination_retains_fixed_checkpoints_and_original_tail_average():
    case = generate_portfolio_scaling_cases(
        [0], asset_counts=[3], horizon_periods=3
    )[0]
    scenario = case.project.scenarios[0]

    result = learn_coordination(
        case.project,
        scenario,
        state_grid_points=5,
        action_grid_points=3,
        iterations=80,
    )

    windows = [
        (candidate.start_iteration, candidate.iteration)
        for candidate in result.candidates
    ]
    assert windows == [(1, 40), (41, 80), (41, 80)]
    assert all(np.isfinite(item.feasible_operating_cost) for item in result.candidates)
    assert result.prices in [item.prices for item in result.candidates]

    polyak = learn_coordination(
        case.project,
        scenario,
        state_grid_points=5,
        action_grid_points=3,
        iterations=80,
        method="polyak",
    )
    assert polyak.method == "polyak"
    assert np.isfinite(polyak.dual_lower_bound)

    with pytest.raises(ValueError, match="coordination method"):
        learn_coordination(
            case.project,
            scenario,
            state_grid_points=5,
            action_grid_points=3,
            iterations=2,
            method="unknown",
        )


def test_reused_recourse_solver_matches_fresh_models_at_multiple_states():
    project = generate_portfolio_scaling_cases(
        [0], asset_counts=[3], horizon_periods=3
    )[0].project
    scenario = project.scenarios[0]
    states = [
        {
            storage.id: storage.minimum_energy_mwh
            + fraction * (storage.energy_capacity_mwh - storage.minimum_energy_mwh)
            for storage in project.storages
        }
        for fraction in (0.0, 0.4, 1.0, 0.0)
    ]
    reused = _RelaxedRecourseSolver(project, scenario, 1, states[0])
    for state in states:
        actual_value, actual_duals = reused.solve(state)
        expected_value, _ = _solve_relaxed_recourse(project, scenario, 1, state)
        assert actual_value == pytest.approx(expected_value, abs=1e-7)
        for other in states:
            other_value, _ = _solve_relaxed_recourse(project, scenario, 1, other)
            supporting_value = actual_value + sum(
                actual_duals[storage_id] * (other[storage_id] - state[storage_id])
                for storage_id in state
            )
            assert supporting_value <= other_value + 1e-7


@pytest.mark.parametrize("reuse_recourse_solver", [False, True])
def test_adaptive_portfolio_cuts_use_reachable_states_without_growing_cache(
    reuse_recourse_solver,
):
    case = generate_portfolio_scaling_cases(
        [0], asset_counts=[3], horizon_periods=3
    )[0]
    library = train_value_library(
        case.project,
        state_grid_points=5,
        action_grid_points=3,
        coordination_iterations=2,
        adaptive_portfolio_cuts=True,
        reuse_recourse_solver=reuse_recourse_solver,
    )
    current = {
        storage.id: storage.initial_energy_mwh
        for storage in case.project.storages
    }

    first = library.portfolio_cuts(case.project, 1, current)
    cached_counts = {
        scenario.id: len(
            library.portfolio_cuts_by_scenario_and_stage[scenario.id][1]
        )
        for scenario in case.project.scenarios
    }
    shifted = {
        storage.id: min(
            storage.energy_capacity_mwh,
            current[storage.id] + 0.1,
        )
        for storage in case.project.storages
    }
    second = library.portfolio_cuts(case.project, 1, shifted)

    assert first is not None
    assert second is not None
    assert all(
        len(first[scenario.id]) > cached_counts[scenario.id]
        for scenario in case.project.scenarios
    )
    assert {
        scenario.id: len(
            library.portfolio_cuts_by_scenario_and_stage[scenario.id][1]
        )
        for scenario in case.project.scenarios
    } == cached_counts


def test_portfolio_scaling_reports_feasibility_and_labels_dual_bound_gap():
    case = generate_portfolio_scaling_cases(
        [0], asset_counts=[3], horizon_periods=3
    )[0]
    report = run_portfolio_scaling([case], PortfolioScalingSettings(
        asset_counts=(3,),
        horizon_periods=3,
        dadp_state_grid_points=5,
        dadp_action_grid_points=3,
        coordination_iterations=2,
        rolling_lookahead_periods=2,
        include_operational_baselines=True,
    ))

    assert report.exact_sanity is not None
    assert report.exact_sanity.joint_energy_state_count == 27
    assert len(report.path_results) == 8
    dadp_rows = [
        row for row in report.path_results if row.policy == DADP_COORDINATED
    ]
    assert all(row.dual_lower_bound_eur is not None for row in dadp_rows)
    assert all(row.online_wall_seconds > 0 for row in dadp_rows)
    assert all(
        row.cost_to_dual_bound_gap_percent is not None
        for row in dadp_rows
    )
    dadp_summary = next(
        item for item in report.summaries if item.policy == DADP_COORDINATED
    )
    expected_cost = sum(
        row.scenario_probability * row.total_cost_eur for row in dadp_rows
    )
    expected_bound = sum(
        row.scenario_probability * row.dual_lower_bound_eur
        for row in dadp_rows
    )
    assert dadp_summary.mean_expected_cost_to_dual_bound_gap_percent == pytest.approx(
        100.0 * (expected_cost - expected_bound) / max(abs(expected_bound), 1.0)
    )
    bayesian_rolling_rows = [
        row for row in report.path_results
        if row.policy == BAYESIAN_STOCHASTIC_ROLLING
    ]
    assert len(bayesian_rolling_rows) == 2
    assert all(row.online_wall_seconds > 0 for row in bayesian_rolling_rows)
    assert all(
        row.final_true_scenario_probability is not None
        for row in bayesian_rolling_rows
    )
    assert max(
        row.maximum_physical_residual_mwh for row in report.path_results
    ) <= 1e-8
    restored = PortfolioScalingReport.from_dict(report.to_dict())
    combined = combine_portfolio_scaling_reports([restored, restored])
    assert restored == report
    assert len(combined.path_results) == 2 * len(report.path_results)
    assert all(summary.path_count == 4 for summary in combined.summaries)


def test_portfolio_scaling_can_skip_fixed_rolling_robustness_baselines():
    case = generate_portfolio_scaling_cases(
        [0], asset_counts=[3], horizon_periods=3
    )[0]
    report = run_portfolio_scaling([case], PortfolioScalingSettings(
        asset_counts=(3,),
        horizon_periods=3,
        dadp_state_grid_points=5,
        dadp_action_grid_points=3,
        coordination_iterations=2,
        rolling_lookahead_periods=2,
        include_operational_baselines=True,
        include_fixed_rolling_baselines=False,
    ))

    assert {row.policy for row in report.path_results} == {
        DADP_COORDINATED, BAYESIAN_STOCHASTIC_ROLLING,
    }


def test_seeded_validation_cases_are_reproducible():
    first = generate_validation_cases([11])[0]
    second = generate_validation_cases([11])[0]

    assert first.parameters == second.parameters
    assert first.project.model_dump(mode="json") == second.project.model_dump(mode="json")

    calibrated = generate_validation_cases([7])[0]
    misspecified = generate_validation_cases([7], calibrated_beliefs=False)[0]
    assert calibrated.belief_std_fraction == calibrated.observation_noise_std_fraction
    assert calibrated.parameters["belief_calibration"] == "matched"
    assert misspecified.belief_std_fraction == .20
    assert misspecified.parameters["belief_calibration"] == "misspecified"

    unlimited = generate_validation_cases([6])[0]
    assert unlimited.project.grid_import_capacity_mw is None
    assert unlimited.project.scenarios[1].grid_import_availability == []


def test_validation_case_supports_a_longer_controlled_horizon():
    case = generate_validation_cases([11], horizon_periods=6)[0]

    assert case.case_id == "seed-11-h6"
    assert case.parameters["horizon_periods"] == 6
    assert case.project.number_of_periods == 6
    assert len(case.project.demand_mwh) == 6
    assert len(case.project.grid_import_price_per_mwh) == 6
    assert case.project.demand_mwh[-1] == case.parameters["future_demand_mwh"]
    assert case.project.grid_import_price_per_mwh[1] == (
        case.parameters["second_period_price_per_mwh"]
    )
    assert case.project.grid_import_price_per_mwh[2] == (
        case.parameters["intermediate_high_price_per_mwh"]
    )
    assert case.project.grid_import_price_per_mwh[3] == (
        case.parameters["second_period_price_per_mwh"]
    )
    assert case.project.scenarios[1].demand_multiplier[0] > 1
    assert case.project.scenarios[1].demand_multiplier[1:] == [1.0] * 5
    assert case.project.scenarios[1].price_multiplier[-1] > 1
    assert case.project.scenarios[1].price_multiplier[:-1] == [1.0] * 5

    with pytest.raises(ValueError, match="at least three"):
        generate_validation_cases([11], horizon_periods=2)


def test_research_harness_compares_dadp_with_exact_paths_and_exports(tmp_path):
    case = generate_validation_cases([0])[0]
    report = run_validation([case], ValidationSettings(
        dadp_state_grid_points=17,
        dadp_action_grid_points=9,
        coordination_iterations=80,
        include_operational_baselines=False,
    ))

    assert {row.policy for row in report.path_results} == {
        JOINT_DP, DADP_COORDINATED, DADP_ZERO_COORDINATION,
    }
    assert len(report.path_results) == 6
    assert {summary.policy for summary in report.summaries} == {
        JOINT_DP, DADP_COORDINATED, DADP_ZERO_COORDINATION,
    }
    assert report.acceptance.comparable_path_count == 2
    assert report.acceptance.passed
    coordinated_rows = [
        row for row in report.path_results if row.policy == DADP_COORDINATED
    ]
    assert all(row.final_true_scenario_probability is not None for row in coordinated_rows)
    assert all(row.mean_posterior_brier_score is not None for row in coordinated_rows)
    assert all(row.mean_posterior_log_loss is not None for row in coordinated_rows)
    coordinated_summary = next(
        summary for summary in report.summaries
        if summary.policy == DADP_COORDINATED
    )
    assert coordinated_summary.mean_final_true_scenario_probability == pytest.approx(1)
    assert coordinated_summary.mean_posterior_brier_score == pytest.approx(0)
    assert {item.dimension for item in report.stratum_summaries} == {
        "demand_to_storage_ratio",
        "grid_regime",
        "horizon_periods",
        "observation_noise_std_fraction",
        "stress_probability",
    }
    assert max(row.maximum_physical_residual_mwh for row in report.path_results) <= 1e-8
    assert all(row.excess_cost_percent >= 0 for row in report.path_results)
    assert all(
        row.exact_cost_eur == pytest.approx(
            next(
                exact.total_cost_eur for exact in report.path_results
                if exact.policy == JOINT_DP
                and exact.case_id == row.case_id
                and exact.scenario_id == row.scenario_id
            )
        )
        for row in report.path_results
    )

    json_path = report.write_json(tmp_path / "report.json")
    csv_path = report.write_csv(tmp_path / "paths.csv")
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    assert payload["settings"]["coordination_iterations"] == 80
    assert payload["settings"]["benchmark_state_grid_points"] == 9
    assert payload["stratum_summaries"]
    assert len(payload["path_results"]) == 6
    assert csv_path.read_text(encoding="utf-8").startswith("case_id,seed,scenario_id")


def test_benchmark_convergence_report_tracks_grid_changes_and_exports(tmp_path):
    case = generate_validation_cases([0])[0]
    report = run_benchmark_convergence([case], (3, 5))

    assert report.grid_points == (3, 5)
    assert len(report.points) == 2
    assert report.points[0].change_from_previous_eur is None
    assert report.points[1].change_from_previous_eur is not None
    assert set(report.points[1].path_costs_eur) == {"normal", "stress"}

    json_path = report.write_json(tmp_path / "convergence.json")
    csv_path = report.write_csv(tmp_path / "convergence.csv")
    assert json.loads(json_path.read_text(encoding="utf-8"))["grid_points"] == [3, 5]
    assert "scenario_id,path_cost_eur" in csv_path.read_text(encoding="utf-8").splitlines()[0]


def test_noisy_paths_use_a_centralized_matched_information_reference():
    case = generate_validation_cases([2])[0]
    report = run_validation([case], ValidationSettings(
        benchmark_quadrature_points=3,
        dadp_state_grid_points=17,
        dadp_action_grid_points=9,
        coordination_iterations=80,
        include_zero_coordination=False,
        include_operational_baselines=False,
    ))

    assert case.observation_noise_std_fraction == .10
    assert {row.policy for row in report.path_results} == {
        JOINT_DP, JOINT_DP_MATCHED_INFORMATION, DADP_COORDINATED,
    }
    exact_rows = {
        row.scenario_id: row for row in report.path_results
        if row.policy == JOINT_DP
    }
    matched_rows = {
        row.scenario_id: row for row in report.path_results
        if row.policy == JOINT_DP_MATCHED_INFORMATION
    }
    dadp_rows = [
        row for row in report.path_results if row.policy == DADP_COORDINATED
    ]

    assert any(
        matched_rows[scenario_id].total_cost_eur
        != pytest.approx(exact_rows[scenario_id].total_cost_eur)
        for scenario_id in matched_rows
    )
    assert all(row.reference_policy == JOINT_DP_MATCHED_INFORMATION for row in dadp_rows)
    assert all(row.matched_information_comparable for row in dadp_rows)
    assert all(not row.exact_information_comparable for row in dadp_rows)
    assert all(
        row.exact_cost_eur
        == pytest.approx(matched_rows[row.scenario_id].total_cost_eur)
        for row in dadp_rows
    )
    assert report.acceptance.comparable_path_count == 2
    assert "matched observations" in report.acceptance.basis
