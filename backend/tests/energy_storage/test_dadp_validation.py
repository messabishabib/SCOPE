import json

import pytest

from app.modules.energy_storage.optimization.benchmarks.validation import (
    DADP_COORDINATED,
    DADP_ZERO_COORDINATION,
    JOINT_DP,
    ValidationSettings,
    generate_validation_cases,
    run_validation,
)


def test_seeded_validation_cases_are_reproducible():
    first = generate_validation_cases([11])[0]
    second = generate_validation_cases([11])[0]

    assert first.parameters == second.parameters
    assert first.project.model_dump(mode="json") == second.project.model_dump(mode="json")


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
    assert len(payload["path_results"]) == 6
    assert csv_path.read_text(encoding="utf-8").startswith("case_id,seed,scenario_id")
