import json

import pytest

from app.modules.energy_storage.optimization.benchmarks.joint_dp import (
    MultiAssetJointDPBenchmark,
)
from app.modules.energy_storage.optimization.benchmarks.portfolio_scaling import (
    BAYESIAN_STOCHASTIC_ROLLING,
    PortfolioScalingSettings,
    generate_portfolio_scaling_cases,
    run_portfolio_scaling,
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
    assert all(
        row.cost_to_dual_bound_gap_percent is not None
        for row in dadp_rows
    )
    bayesian_rolling_rows = [
        row for row in report.path_results
        if row.policy == BAYESIAN_STOCHASTIC_ROLLING
    ]
    assert len(bayesian_rolling_rows) == 2
    assert all(
        row.final_true_scenario_probability is not None
        for row in bayesian_rolling_rows
    )
    assert max(
        row.maximum_physical_residual_mwh for row in report.path_results
    ) <= 1e-8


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
