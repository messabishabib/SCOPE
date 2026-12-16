"""Energy dispatch, uncertainty, rolling-horizon, and simulation tests."""

from time import sleep

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.modules.energy_storage.optimization.benchmarks import TwoAssetJointDPBenchmark
from app.modules.energy_storage.optimization.dadp import BayesianDADPPolicy
from app.modules.energy_storage.optimization.dadp.beliefs import normalized_probabilities, update_probabilities
from app.modules.energy_storage.optimization.solve import solve
from app.modules.energy_storage.optimization.stochastic.solve import solve as solve_stochastic
from app.modules.energy_storage.schemas import EnergyOptimizationRequest, EnergyPlanningMode, EnergyProject, EnergyScenario, EnergySimulationRequest, StorageAsset
from app.modules.energy_storage.services.demo import energy_demo_project
from app.modules.energy_storage.services.runs import prepare_rolling_project
from app.modules.energy_storage.services.simulation import simulate


def project(prices=(10, 100), demand=(10, 10), initial=0, terminal=0, efficiency=1):
    return EnergyProject(name="test storage", number_of_periods=2, interval_hours=1, currency="EUR",
        storage=StorageAsset(name="store", energy_capacity_mwh=10, initial_energy_mwh=initial,
            terminal_energy_minimum_mwh=terminal, maximum_charge_power_mw=10, maximum_discharge_power_mw=10,
            charge_efficiency=efficiency, discharge_efficiency=efficiency),
        demand_mwh=list(demand), renewable_generation_mwh=[0, 0], grid_import_price_per_mwh=list(prices),
        grid_export_price_per_mwh=[0, 0], shortage_penalty_per_mwh=10000)


def test_storage_shifts_grid_energy_to_low_price_period():
    result = solve(project())
    assert result.status == "optimal"
    assert result.periods[0].charge_power_mw == pytest.approx(10)
    assert result.periods[1].discharge_power_mw == pytest.approx(10)
    assert result.periods[0].grid_import_mwh == pytest.approx(20)
    assert result.periods[1].grid_import_mwh == pytest.approx(0)
    assert result.costs.total == pytest.approx(200)
    assert result.diagnostics["solution_validated"] is True


def test_terminal_requirement_prevents_end_horizon_depletion():
    result = solve(project(prices=(100, 100), demand=(5, 5), initial=5, terminal=5))
    assert sum(x.discharge_power_mw for x in result.periods) == pytest.approx(0)
    assert result.periods[-1].stored_energy_end_mwh >= 5


def test_asset_specific_terminal_values_direct_energy_to_the_higher_value_storage():
    source = project(prices=(50, 50), demand=(0, 0))
    source.storage.terminal_energy_value_per_mwh = 0
    source.storages.append(StorageAsset(
        id="high-value", name="High-value storage", energy_capacity_mwh=10, initial_energy_mwh=0,
        terminal_energy_minimum_mwh=0, terminal_energy_value_per_mwh=100,
        maximum_charge_power_mw=10, maximum_discharge_power_mw=10,
        charge_efficiency=1, discharge_efficiency=1,
    ))

    result = solve(source)

    final_by_storage = {item.storage_id: item.stored_energy_end_mwh for item in result.periods[-1].storage_dispatches}
    assert final_by_storage[source.storage.id] == pytest.approx(0)
    assert final_by_storage["high-value"] == pytest.approx(10)
    assert result.costs.terminal_value == pytest.approx(1000)
    assert result.costs.terminal_value_by_storage == pytest.approx({source.storage.id: 0, "high-value": 1000})
    assert result.diagnostics["terminal_energy_value_per_mwh_by_storage"] == {source.storage.id: 0, "high-value": 100}


def test_project_terminal_value_remains_the_fallback_for_legacy_assets():
    source = project(prices=(50, 50), demand=(0, 0))
    source.terminal_energy_value_per_mwh = 100

    result = solve(source)

    assert source.storage.terminal_energy_value_per_mwh is None
    assert result.periods[-1].stored_energy_end_mwh == pytest.approx(10)
    assert result.costs.terminal_value_by_storage[source.storage.id] == pytest.approx(1000)


def test_asset_terminal_value_must_be_nonnegative():
    payload = project().storage.model_dump(mode="json")
    payload["terminal_energy_value_per_mwh"] = -1

    with pytest.raises(ValueError, match="greater than or equal to 0"):
        StorageAsset.model_validate(payload)


def test_demo_configures_distinct_terminal_values_by_storage():
    demo = energy_demo_project()

    assert {storage.id: storage.terminal_energy_value_per_mwh for storage in demo.storages} == {
        "upper-reservoir": 35,
        "valley-battery": 65,
    }


def test_charge_and_discharge_are_mutually_exclusive():
    result = solve(project())
    assert all(min(x.charge_power_mw, x.discharge_power_mw) == pytest.approx(0) for x in result.periods)


def test_grid_import_capacity_creates_unserved_energy_and_scales_with_interval_duration():
    source = project(prices=(100, 100), demand=(10, 10))
    source.interval_hours = 0.5
    source.grid_import_capacity_mw = 8

    result = solve(source)

    assert result.status == "optimal"
    assert all(period.grid_import_mwh <= 4 + 1e-6 for period in result.periods)
    assert result.total_unserved_mwh == pytest.approx(12)
    assert result.costs.shortage == pytest.approx(120000)
    assert result.diagnostics["maximum_grid_import_limit_violation_mwh"] <= 1e-6
    assert result.diagnostics["solution_validated"] is True


def test_grid_export_capacity_forces_renewable_curtailment():
    source = project(prices=(10, 10), demand=(0, 0), initial=10, terminal=10)
    source.renewable_generation_mwh = [10, 0]
    source.grid_export_price_per_mwh = [5, 0]
    source.grid_export_capacity_mw = 3

    result = solve(source)

    assert result.periods[0].grid_export_mwh == pytest.approx(3)
    assert result.periods[0].renewable_curtailment_mwh == pytest.approx(7)
    assert result.diagnostics["maximum_grid_export_limit_violation_mwh"] <= 1e-6
    assert result.diagnostics["solution_validated"] is True


def test_time_varying_grid_availability_derates_import_capacity():
    source = project(prices=(100, 100), demand=(10, 10))
    source.grid_import_capacity_mw = 10
    source.grid_import_availability = [.5, 0]

    result = solve(source)

    assert [period.grid_import_mwh for period in result.periods] == pytest.approx([5, 0])
    assert [period.grid_import_availability for period in result.periods] == pytest.approx([.5, 0])
    assert result.total_unserved_mwh == pytest.approx(15)
    assert result.diagnostics["grid_import_outage_periods"] == 1
    assert result.diagnostics["solution_validated"] is True


def test_grid_availability_requires_capacity_and_values_between_zero_and_one():
    payload = project().model_dump(mode="json")
    payload["grid_import_availability"] = [1, 0]
    with pytest.raises(ValueError, match="requires grid_import_capacity_mw"):
        EnergyProject.model_validate(payload)

    payload["grid_import_capacity_mw"] = 10
    payload["grid_import_availability"] = [1, 1.1]
    with pytest.raises(ValueError, match="cannot exceed one"):
        EnergyProject.model_validate(payload)


def test_multiple_storage_units_have_independent_dispatch_and_states():
    source = project(prices=(10, 100), demand=(20, 20))
    source.storages.append(StorageAsset(
        id="fast-battery", name="Fast battery", energy_capacity_mwh=6, initial_energy_mwh=0,
        terminal_energy_minimum_mwh=0, maximum_charge_power_mw=6, maximum_discharge_power_mw=6,
        charge_efficiency=1, discharge_efficiency=1,
    ))
    result = solve(source)
    assert result.status == "optimal"
    assert result.diagnostics["storage_count"] == 2
    assert all(len(period.storage_dispatches) == 2 for period in result.periods)
    for period in result.periods:
        assert period.charge_power_mw == pytest.approx(sum(asset.charge_power_mw for asset in period.storage_dispatches))
        assert period.discharge_power_mw == pytest.approx(sum(asset.discharge_power_mw for asset in period.storage_dispatches))
        assert period.stored_energy_end_mwh == pytest.approx(sum(asset.stored_energy_end_mwh for asset in period.storage_dispatches))
    assert {asset.storage_id for asset in result.periods[0].storage_dispatches} == {source.storages[0].id, "fast-battery"}


def test_legacy_single_storage_payload_is_migrated_to_portfolio_contract():
    payload = project().model_dump(mode="json")
    first = payload["storages"][0]
    payload.pop("storages")
    payload["storage"] = first
    migrated = EnergyProject.model_validate(payload)
    assert len(migrated.storages) == 1
    assert migrated.storage.id == first["id"]
    assert "storages" in migrated.model_dump(mode="json")


def test_energy_api_runs_real_demo_model():
    with TestClient(app) as client:
        projects = client.get("/api/energy/projects")
        assert projects.status_code == 200
        project = projects.json()[0]
        project_id = project["id"]
        response = client.post(f"/api/energy/projects/{project_id}/runs", json={"time_limit_seconds": 20})
        assert response.status_code == 202
        run_id = response.json()["id"]
        for _ in range(100):
            run = client.get(f"/api/energy/runs/{run_id}").json()
            if run["status"] not in {"queued", "running"}:
                break
            sleep(.05)
        assert run["status"] == "optimal"
        assert run["result"]["diagnostics"]["solution_validated"] is True
        assert set(run["result"]["costs"]["terminal_value_by_storage"]) == {storage["id"] for storage in project["storages"]}
        assert len(run["result"]["periods"]) == 24


def stochastic_project():
    base = project(prices=(10, 100), demand=(10, 10))
    base.scenarios = [
        EnergyScenario(id="normal", name="Normal", probability=.7, demand_multiplier=[1,1], renewable_multiplier=[1,1], price_multiplier=[1,1], natural_inflow_mwh=[0,0]),
        EnergyScenario(id="peak", name="Peak", probability=.3, demand_multiplier=[1,1.5], renewable_multiplier=[1,1], price_multiplier=[1,1.2], natural_inflow_mwh=[0,0]),
    ]
    return base


def spill_project():
    source = EnergyProject(
        name="spill test",
        number_of_periods=1,
        interval_hours=1,
        currency="EUR",
        storage=StorageAsset(
            id="reservoir",
            name="Reservoir",
            energy_capacity_mwh=10,
            initial_energy_mwh=10,
            terminal_energy_minimum_mwh=0,
            maximum_charge_power_mw=10,
            maximum_discharge_power_mw=10,
            charge_efficiency=1,
            discharge_efficiency=1,
            variable_discharge_cost_per_mwh=10,
        ),
        demand_mwh=[0],
        renewable_generation_mwh=[0],
        grid_import_price_per_mwh=[0],
        grid_export_price_per_mwh=[0],
        shortage_penalty_per_mwh=10000,
        spill_penalty_per_mwh=1,
        scenarios=[
            EnergyScenario(id="dry", name="Dry", probability=.5, demand_multiplier=[1], renewable_multiplier=[1], price_multiplier=[1], natural_inflow_mwh=[0]),
            EnergyScenario(id="wet", name="Wet", probability=.5, demand_multiplier=[1], renewable_multiplier=[1], price_multiplier=[1], natural_inflow_mwh=[5]),
        ],
    )
    return source


def test_stochastic_model_shares_immediate_physical_decision():
    result = solve_stochastic(stochastic_project(), commitment_periods=1)
    assert result.status == "optimal"
    assert len(result.scenario_performance) == 2
    assert result.recommended_action is not None
    assert result.diagnostics["maximum_nonanticipativity_residual"] <= 1e-6
    assert result.diagnostics["solution_validated"] is True


def test_stochastic_model_prices_terminal_energy_by_storage_and_scenario():
    source = stochastic_project()
    source.demand_mwh = [0, 0]
    source.grid_import_price_per_mwh = [50, 50]
    source.storage.terminal_energy_value_per_mwh = 0
    source.storages.append(StorageAsset(
        id="high-value", name="High-value storage", energy_capacity_mwh=10, initial_energy_mwh=0,
        terminal_energy_minimum_mwh=0, terminal_energy_value_per_mwh=100,
        maximum_charge_power_mw=10, maximum_discharge_power_mw=10,
        charge_efficiency=1, discharge_efficiency=1,
    ))

    result = solve_stochastic(source, commitment_periods=1)

    assert result.costs.terminal_value_by_storage == pytest.approx({source.storage.id: 0, "high-value": 1000})
    assert all(item.terminal_value_by_storage == pytest.approx({source.storage.id: 0, "high-value": 1000}) for item in result.scenario_performance)
    assert result.diagnostics["terminal_energy_value_per_mwh_by_storage"] == {source.storage.id: 0, "high-value": 100}


def test_stochastic_model_enforces_grid_capacity_in_every_scenario():
    source = stochastic_project()
    source.grid_import_capacity_mw = 5

    result = solve_stochastic(source, commitment_periods=1)

    assert result.status == "optimal"
    assert all(period.grid_import_mwh <= 5 + 1e-6 for period in result.periods)
    assert result.total_unserved_mwh > 0
    assert result.diagnostics["maximum_grid_import_limit_violation_mwh"] <= 1e-6
    assert result.diagnostics["solution_validated"] is True


def test_stochastic_scenario_can_override_grid_availability():
    source = stochastic_project()
    source.grid_import_capacity_mw = 10
    source.scenarios[0].grid_import_availability = [1, 1]
    source.scenarios[1].grid_import_availability = [1, 0]

    result = solve_stochastic(source, commitment_periods=1)

    performance = {item.scenario_id: item for item in result.scenario_performance}
    assert performance["normal"].total_unserved_mwh == pytest.approx(0)
    assert performance["peak"].total_unserved_mwh == pytest.approx(15)
    assert performance["peak"].grid_import_outage_periods == 1
    assert result.diagnostics["grid_import_outage_scenario_periods"] == 1
    assert result.diagnostics["solution_validated"] is True


def test_stochastic_portfolio_supports_asset_specific_inflows_and_commitments():
    source = stochastic_project()
    source.storages.append(StorageAsset(
        id="river-store", name="River store", energy_capacity_mwh=8, initial_energy_mwh=0,
        terminal_energy_minimum_mwh=0, maximum_charge_power_mw=4, maximum_discharge_power_mw=4,
        charge_efficiency=1, discharge_efficiency=1,
    ))
    source.scenarios[0].natural_inflow_mwh_by_storage = {"river-store": [0, 4]}
    source.scenarios[1].natural_inflow_mwh_by_storage = {"river-store": [0, 2]}
    result = solve_stochastic(source, commitment_periods=1)
    assert result.status == "optimal"
    assert result.diagnostics["storage_count"] == 2
    assert result.diagnostics["maximum_nonanticipativity_residual"] <= 1e-6
    assert len(result.recommended_action.storage_actions) == 2
    assert all(set(performance.terminal_energy_mwh_by_storage) == {storage.id for storage in source.storages} for performance in result.scenario_performance)


def test_stochastic_spill_is_bounded_costed_and_reported_by_scenario_and_storage():
    result = solve_stochastic(spill_project(), commitment_periods=1)

    assert result.status == "optimal"
    assert result.total_spilled_inflow_mwh == pytest.approx(2.5)
    assert result.periods[0].spilled_inflow_mwh == pytest.approx(2.5)
    assert result.periods[0].storage_dispatches[0].spilled_inflow_mwh == pytest.approx(2.5)
    performance = {item.scenario_id: item for item in result.scenario_performance}
    assert performance["dry"].total_spilled_inflow_mwh == pytest.approx(0)
    assert performance["wet"].total_spilled_inflow_mwh == pytest.approx(5)
    assert performance["wet"].spilled_inflow_mwh_by_storage == pytest.approx({"reservoir": 5})
    assert result.costs.spillage == pytest.approx(2.5)
    assert result.costs.total == pytest.approx(2.5)
    assert result.objective_value == pytest.approx(result.costs.total)
    assert result.diagnostics["maximum_spill_limit_violation_mwh"] <= 1e-6
    assert result.diagnostics["solution_validated"] is True


def test_rolling_horizon_updates_each_storage_state():
    source = stochastic_project()
    source.storage.terminal_energy_value_per_mwh = 40
    source.storages.append(StorageAsset(
        id="second", name="Second", energy_capacity_mwh=12, initial_energy_mwh=3,
        terminal_energy_minimum_mwh=0, terminal_energy_value_per_mwh=70,
        maximum_charge_power_mw=4, maximum_discharge_power_mw=4,
        charge_efficiency=1, discharge_efficiency=1,
    ))
    rolling = prepare_rolling_project(source, EnergyOptimizationRequest(
        current_period=0, lookahead_periods=1,
        current_energy_mwh_by_storage={source.storages[0].id: 4, "second": 7},
    ))
    assert {storage.id: storage.initial_energy_mwh for storage in rolling.storages} == {source.storages[0].id: 4, "second": 7}
    assert {storage.id: storage.terminal_energy_value_per_mwh for storage in rolling.storages} == {source.storage.id: 40, "second": 70}


def test_rolling_horizon_slices_forecasts_and_updates_state():
    source = stochastic_project()
    source.grid_import_capacity_mw = 10
    source.grid_import_availability = [1, .5]
    source.scenarios[1].grid_import_availability = [1, 0]
    rolling = prepare_rolling_project(source, EnergyOptimizationRequest(mode=EnergyPlanningMode.stochastic, current_period=1, current_energy_mwh=6, lookahead_periods=1))
    assert rolling.number_of_periods == 1
    assert rolling.storage.initial_energy_mwh == 6
    assert rolling.demand_mwh == [10]
    assert rolling.grid_import_availability == [.5]
    assert rolling.scenarios[0].grid_import_availability == []
    assert rolling.scenarios[1].grid_import_availability == [0]
    assert rolling.scenarios[1].demand_multiplier == [1.5]


def test_stochastic_energy_api_returns_scenario_performance():
    with TestClient(app) as client:
        project_id = client.get("/api/energy/projects").json()[0]["id"]
        response = client.post(f"/api/energy/projects/{project_id}/runs", json={"mode":"stochastic","current_period":0,"lookahead_periods":12,"commitment_periods":1})
        assert response.status_code == 202
        run_id = response.json()["id"]
        for _ in range(120):
            run = client.get(f"/api/energy/runs/{run_id}").json()
            if run["status"] not in {"queued","running"}: break
            sleep(.05)
        assert run["status"] == "optimal"
        assert len(run["result"]["scenario_performance"]) >= 2
        assert run["result"]["recommended_action"]["period"] == 0


def test_simulation_reoptimizes_and_updates_state_on_the_same_realized_path():
    source = stochastic_project()
    source.storages.append(StorageAsset(
        id="simulation-battery", name="Simulation battery", energy_capacity_mwh=5, initial_energy_mwh=2,
        terminal_energy_minimum_mwh=0, maximum_charge_power_mw=2, maximum_discharge_power_mw=2,
        charge_efficiency=1, discharge_efficiency=1,
    ))
    result = simulate(source, EnergySimulationRequest(
        policies=[EnergyPlanningMode.deterministic, EnergyPlanningMode.stochastic],
        realized_scenario_id="peak",
        horizon_periods=2,
        lookahead_periods=2,
    ))

    assert result.status == "optimal"
    assert len(result.policy_results) == 2
    deterministic, stochastic = result.policy_results
    assert len(deterministic.steps) == len(stochastic.steps) == 2
    assert [step.realized_demand_mwh for step in deterministic.steps] == [step.realized_demand_mwh for step in stochastic.steps]
    assert deterministic.steps[1].stored_energy_start_mwh == pytest.approx(deterministic.steps[0].stored_energy_end_mwh)
    assert stochastic.steps[1].stored_energy_start_mwh == pytest.approx(stochastic.steps[0].stored_energy_end_mwh)
    assert all(len(step.storage_steps) == 2 for policy in result.policy_results for step in policy.steps)
    for policy in result.policy_results:
        previous = {asset.storage_id: asset.stored_energy_end_mwh for asset in policy.steps[0].storage_steps}
        current = {asset.storage_id: asset.stored_energy_start_mwh for asset in policy.steps[1].storage_steps}
        assert current == pytest.approx(previous)
    assert deterministic.costs.total == pytest.approx(sum(step.period_cost for step in deterministic.steps))
    assert result.diagnostics["same_realized_path_for_all_policies"] is True


def test_simulation_charges_realized_spill_consistently_with_the_optimizer():
    source = spill_project()
    result = simulate(source, EnergySimulationRequest(
        policies=[EnergyPlanningMode.deterministic, EnergyPlanningMode.stochastic],
        realized_scenario_id="wet",
        horizon_periods=1,
        lookahead_periods=1,
    ))

    for policy in result.policy_results:
        assert policy.total_spilled_inflow_mwh == pytest.approx(5)
        assert policy.steps[0].spilled_inflow_mwh == pytest.approx(5)
        assert policy.costs.spillage == pytest.approx(5)
        assert policy.costs.total == pytest.approx(5)
        assert policy.steps[0].period_cost == pytest.approx(5)


def test_simulation_credits_terminal_energy_by_storage():
    source = project(prices=(50, 50), demand=(0, 0), initial=2)
    source.grid_import_capacity_mw = 0
    source.storage.terminal_energy_value_per_mwh = 10
    source.storage.variable_charge_cost_per_mwh = 100
    source.storage.variable_discharge_cost_per_mwh = 100
    source.storages.append(StorageAsset(
        id="second", name="Second", energy_capacity_mwh=10, initial_energy_mwh=3,
        terminal_energy_minimum_mwh=0, terminal_energy_value_per_mwh=20,
        maximum_charge_power_mw=10, maximum_discharge_power_mw=10,
        charge_efficiency=1, discharge_efficiency=1,
        variable_charge_cost_per_mwh=100, variable_discharge_cost_per_mwh=100,
    ))

    result = simulate(source, EnergySimulationRequest(
        policies=[EnergyPlanningMode.deterministic], horizon_periods=1, lookahead_periods=1,
    ))

    policy = result.policy_results[0]
    assert policy.costs.terminal_value_by_storage == pytest.approx({source.storage.id: 20, "second": 60})
    assert policy.costs.terminal_value == pytest.approx(80)
    assert policy.costs.total == pytest.approx(-80)


def test_simulation_enforces_grid_outage_and_prices_unserved_energy():
    source = stochastic_project()
    source.grid_import_capacity_mw = 0
    source.storages[0].initial_energy_mwh = 0

    result = simulate(source, EnergySimulationRequest(
        policies=[EnergyPlanningMode.deterministic],
        realized_scenario_id="normal",
        horizon_periods=1,
        lookahead_periods=1,
    ))

    policy = result.policy_results[0]
    step = policy.steps[0]
    assert step.grid_import_mwh == pytest.approx(0)
    assert step.unserved_energy_mwh == pytest.approx(10)
    assert policy.total_unserved_mwh == pytest.approx(10)
    assert policy.costs.shortage == pytest.approx(100000)
    assert policy.costs.total == pytest.approx(step.period_cost)


def test_simulation_applies_realized_scenario_outage_profile():
    source = stochastic_project()
    source.grid_import_capacity_mw = 10
    source.scenarios[0].grid_import_availability = [0, 1]
    source.storages[0].initial_energy_mwh = 0

    result = simulate(source, EnergySimulationRequest(
        policies=[EnergyPlanningMode.deterministic],
        realized_scenario_id="normal",
        horizon_periods=1,
        lookahead_periods=1,
    ))

    step = result.policy_results[0].steps[0]
    assert step.realized_grid_import_availability == pytest.approx(0)
    assert step.grid_import_mwh == pytest.approx(0)
    assert step.unserved_energy_mwh == pytest.approx(10)


def test_simulation_clips_discharge_when_realized_surplus_cannot_be_exported():
    source = project(prices=(100, 100), demand=(10, 10), initial=10)
    source.grid_export_capacity_mw = 0
    source.scenarios = [EnergyScenario(
        id="zero-demand",
        name="Zero realized demand",
        probability=1,
        demand_multiplier=[0, 1],
        renewable_multiplier=[1, 1],
        price_multiplier=[1, 1],
        natural_inflow_mwh=[0, 0],
    )]

    result = simulate(source, EnergySimulationRequest(
        policies=[EnergyPlanningMode.deterministic],
        realized_scenario_id="zero-demand",
        horizon_periods=1,
        lookahead_periods=1,
    ))

    step = result.policy_results[0].steps[0]
    assert step.planned_discharge_power_mw == pytest.approx(10)
    assert step.applied_discharge_power_mw == pytest.approx(0)
    assert step.grid_export_mwh == pytest.approx(0)
    assert step.stored_energy_end_mwh == pytest.approx(10)
    assert step.action_adjusted is True


def test_energy_simulation_api_runs_in_background():
    with TestClient(app) as client:
        project_id = client.get("/api/energy/projects").json()[0]["id"]
        response = client.post(f"/api/energy/projects/{project_id}/simulations", json={
            "policies": ["deterministic", "stochastic"],
            "realized_scenario_id": "evening-stress",
            "horizon_periods": 2,
            "lookahead_periods": 2,
        })
        assert response.status_code == 202
        run_id = response.json()["id"]
        for _ in range(160):
            run = client.get(f"/api/energy/simulations/{run_id}").json()
            if run["status"] not in {"queued", "running"}:
                break
            sleep(.05)
        assert run["status"] == "optimal"
        assert len(run["result"]["policy_results"]) == 2
        assert all(len(policy["steps"]) == 2 for policy in run["result"]["policy_results"])


def bayesian_dadp_project():
    source = project(prices=(10, 100), demand=(10, 10))
    source.scenarios = [
        EnergyScenario(
            id="low", name="Low demand", probability=.5,
            demand_multiplier=[1, 1], renewable_multiplier=[1, 1],
            price_multiplier=[1, 1], natural_inflow_mwh=[0, 0],
        ),
        EnergyScenario(
            id="high", name="High demand", probability=.5,
            demand_multiplier=[2, 2], renewable_multiplier=[1, 1],
            price_multiplier=[1, 1], natural_inflow_mwh=[0, 0],
        ),
    ]
    return source


def two_storage_bayesian_dadp_project():
    """Small portfolio where an early observation predicts a later price spike."""
    return EnergyProject(
        name="two-storage Bayesian DADP experiment",
        number_of_periods=3,
        interval_hours=1,
        currency="EUR",
        storages=[
            StorageAsset(
                id="reservoir", name="Reservoir", energy_capacity_mwh=8,
                initial_energy_mwh=0, terminal_energy_minimum_mwh=0,
                maximum_charge_power_mw=10, maximum_discharge_power_mw=10,
                charge_efficiency=.8, discharge_efficiency=.8,
            ),
            StorageAsset(
                id="battery", name="Battery", energy_capacity_mwh=4,
                initial_energy_mwh=0, terminal_energy_minimum_mwh=0,
                maximum_charge_power_mw=4.5, maximum_discharge_power_mw=4.5,
                charge_efficiency=.95, discharge_efficiency=.95,
                variable_charge_cost_per_mwh=1,
                variable_discharge_cost_per_mwh=1,
            ),
        ],
        demand_mwh=[5, 5, 12],
        renewable_generation_mwh=[0, 0, 0],
        grid_import_price_per_mwh=[20, 20, 20],
        grid_export_price_per_mwh=[0, 0, 0],
        shortage_penalty_per_mwh=10000,
        scenarios=[
            EnergyScenario(
                id="normal", name="Normal", probability=.95,
                demand_multiplier=[1, 1, 1], renewable_multiplier=[1, 1, 1],
                price_multiplier=[1, 1, 1], natural_inflow_mwh=[0, 0, 0],
            ),
            EnergyScenario(
                id="stress", name="Stress", probability=.05,
                # Period-zero demand is an observable leading indicator for
                # the period-two price spike.
                demand_multiplier=[2, 1, 1], renewable_multiplier=[1, 1, 1],
                price_multiplier=[1, 1, 5], natural_inflow_mwh=[0, 0, 0],
            ),
        ],
    )


def test_bayesian_update_moves_probability_toward_matching_scenario():
    source = bayesian_dadp_project()
    prior = normalized_probabilities(source)

    posterior = update_probabilities(
        source,
        prior,
        0,
        observed_demand_mwh=20,
        observed_renewable_mwh=0,
        observed_import_price_per_mwh=10,
        observation_std_fraction=.1,
    )

    assert sum(posterior.values()) == pytest.approx(1)
    assert posterior["high"] > .999
    assert posterior["low"] < .001


def test_bayesian_likelihood_uses_common_base_forecast_noise_scale():
    source = bayesian_dadp_project()

    posterior = update_probabilities(
        source,
        normalized_probabilities(source),
        0,
        observed_demand_mwh=15,
        observed_renewable_mwh=0,
        observed_import_price_per_mwh=10,
        observation_std_fraction=.1,
    )

    assert posterior == pytest.approx({"low": .5, "high": .5})


def test_bayesian_update_can_learn_from_asset_inflow():
    source = bayesian_dadp_project()
    source.scenarios[1].demand_multiplier = [1, 1]
    source.scenarios[0].natural_inflow_mwh_by_storage = {source.storage.id: [0, 0]}
    source.scenarios[1].natural_inflow_mwh_by_storage = {source.storage.id: [5, 5]}

    posterior = update_probabilities(
        source,
        normalized_probabilities(source),
        0,
        observed_demand_mwh=10,
        observed_renewable_mwh=0,
        observed_import_price_per_mwh=10,
        observed_inflow_mwh_by_storage={source.storage.id: 5},
        observation_std_fraction=.1,
    )

    assert posterior["high"] > .999


def test_bayesian_dadp_transfers_future_value_into_coordinated_dispatch():
    source = bayesian_dadp_project()
    policy = BayesianDADPPolicy.train(source, state_grid_points=21, action_grid_points=11)

    result = policy.solve_period(0, {source.storage.id: 0})

    assert result.status == "optimal"
    assert result.planning_mode == EnergyPlanningMode.bayesian_dadp
    assert result.periods[0].charge_power_mw == pytest.approx(10)
    assert result.diagnostics["continuation_value_per_mwh_by_storage"][source.storage.id] > 90
    assert result.diagnostics["value_function_structure"].startswith("sum of univariate")
    assert result.costs.terminal_value == 0
    assert result.costs.total == pytest.approx(
        result.costs.grid_import
        - result.costs.grid_export_revenue
        + result.costs.charging
        + result.costs.discharging
        + result.costs.shortage
        + result.costs.spillage
    )
    assert result.diagnostics["dadp_continuation_credit"] > 0
    assert result.diagnostics["dadp_surrogate_objective_value"] == pytest.approx(
        result.costs.total - result.diagnostics["dadp_continuation_credit"]
    )


def test_bayesian_dadp_supports_one_persistent_scenario():
    source = bayesian_dadp_project()
    source.scenarios = source.scenarios[:1]
    source.scenarios[0].probability = 1.0
    policy = BayesianDADPPolicy.train(source, state_grid_points=9, action_grid_points=5)

    result = policy.solve_period(0, {source.storage.id: 0})

    assert result.status == "optimal"
    assert result.diagnostics["scenario_probabilities"] == {"low": 1.0}


def test_bayesian_dadp_clamps_roundoff_in_expected_grid_availability():
    source = bayesian_dadp_project()
    policy = BayesianDADPPolicy.train(source, state_grid_points=9, action_grid_points=5)
    policy.probabilities = {"low": .500000000001, "high": .5}

    result = policy.solve_period(0, {source.storage.id: 0})

    assert result.status == "optimal"
    assert result.periods[0].grid_import_availability == 1


def test_bayesian_dadp_weights_branched_costs_instead_of_averaging_inputs():
    source = EnergyProject(
        name="Bayesian branch regression",
        number_of_periods=2,
        interval_hours=1,
        currency="EUR",
        storages=[StorageAsset(
            id="store", name="Store", energy_capacity_mwh=5,
            initial_energy_mwh=0, terminal_energy_minimum_mwh=0,
            maximum_charge_power_mw=5, maximum_discharge_power_mw=5,
            charge_efficiency=1, discharge_efficiency=1,
        )],
        demand_mwh=[5, 5],
        renewable_generation_mwh=[0, 0],
        grid_import_price_per_mwh=[1, 100],
        grid_export_price_per_mwh=[0, 0],
        grid_import_capacity_mw=10,
        shortage_penalty_per_mwh=10000,
        scenarios=[
            EnergyScenario(
                id="normal", name="Normal", probability=.95,
                demand_multiplier=[1, 1], renewable_multiplier=[1, 1],
                price_multiplier=[1, 1], natural_inflow_mwh=[0, 0],
            ),
            EnergyScenario(
                id="stress", name="Stress", probability=.05,
                demand_multiplier=[2, 1], renewable_multiplier=[1, 1],
                price_multiplier=[1, 1], natural_inflow_mwh=[0, 0],
            ),
        ],
    )
    policy = BayesianDADPPolicy.train(source, state_grid_points=11, action_grid_points=11)

    result = policy.solve_period(0, {"store": 0})

    # Averaging demand first would leave 4.75 MWh of apparent grid headroom
    # and charge the store. Scenario-weighted shortage cost correctly makes
    # one common hold action optimal because stress demand already reaches the
    # import limit.
    assert result.status == "optimal"
    assert result.recommended_action.charge_power_mw == pytest.approx(0)
    assert result.recommended_action.discharge_power_mw == pytest.approx(0)
    assert result.total_unserved_mwh == pytest.approx(0)
    assert result.diagnostics["online_decision_structure"].startswith(
        "common storage action with scenario-specific"
    )
    assert {item.scenario_id: item.probability for item in result.scenario_performance} == pytest.approx({
        "normal": .95,
        "stress": .05,
    })


def test_bayesian_dadp_simulation_updates_beliefs_between_decisions():
    source = bayesian_dadp_project()

    result = simulate(source, EnergySimulationRequest(
        policies=[EnergyPlanningMode.bayesian_dadp],
        realized_scenario_id="high",
        horizon_periods=2,
        dadp_state_grid_points=11,
        dadp_action_grid_points=5,
    ))

    policy = result.policy_results[0]
    assert policy.status == "optimal"
    assert policy.planning_mode == EnergyPlanningMode.bayesian_dadp
    assert policy.steps[0].scenario_probabilities == pytest.approx({"low": .5, "high": .5})
    assert policy.steps[1].scenario_probabilities["high"] > .999


def test_bayesian_dadp_coordinates_two_assets_after_learning_stress_regime():
    source = two_storage_bayesian_dadp_project()

    result = simulate(source, EnergySimulationRequest(
        policies=[
            EnergyPlanningMode.deterministic,
            EnergyPlanningMode.stochastic,
            EnergyPlanningMode.bayesian_dadp,
        ],
        realized_scenario_id="stress",
        horizon_periods=3,
        lookahead_periods=3,
        dadp_state_grid_points=41,
        dadp_action_grid_points=21,
    ))

    policies = {item.planning_mode: item for item in result.policy_results}
    dadp = policies[EnergyPlanningMode.bayesian_dadp]
    deterministic = policies[EnergyPlanningMode.deterministic]
    stochastic = policies[EnergyPlanningMode.stochastic]

    assert result.status == "optimal"
    assert dadp.steps[0].scenario_probabilities == pytest.approx({"normal": .95, "stress": .05})
    assert dadp.steps[1].scenario_probabilities["stress"] > .999

    charge_by_storage = {
        asset.storage_id: asset.applied_charge_power_mw
        for asset in dadp.steps[1].storage_steps
    }
    discharge_by_storage = {
        asset.storage_id: asset.applied_discharge_power_mw
        for asset in dadp.steps[2].storage_steps
    }
    assert charge_by_storage["reservoir"] > 0
    assert charge_by_storage["battery"] > 0
    assert discharge_by_storage["reservoir"] > 0
    assert discharge_by_storage["battery"] > 0
    assert dadp.costs.total < deterministic.costs.total
    assert dadp.costs.total < stochastic.costs.total

    storage_by_id = {storage.id: storage for storage in source.storages}
    for step in dadp.steps:
        assert {asset.storage_id for asset in step.storage_steps} == {"reservoir", "battery"}
        for asset in step.storage_steps:
            storage = storage_by_id[asset.storage_id]
            expected_end = (
                asset.stored_energy_start_mwh
                + storage.charge_efficiency * asset.applied_charge_power_mw * source.interval_hours
                - asset.applied_discharge_power_mw * source.interval_hours / storage.discharge_efficiency
                + asset.realized_inflow_mwh
                - asset.spilled_inflow_mwh
            )
            assert asset.stored_energy_end_mwh == pytest.approx(expected_end)


def test_bayesian_dadp_matches_grid_exact_two_asset_joint_dp_benchmark():
    source = two_storage_bayesian_dadp_project()
    benchmark = TwoAssetJointDPBenchmark(source, state_grid_points=9)
    exact_paths = {
        scenario_id: benchmark.evaluate_path(scenario_id)
        for scenario_id in ("normal", "stress")
    }

    for scenario_id, exact in exact_paths.items():
        result = simulate(source, EnergySimulationRequest(
            policies=[EnergyPlanningMode.bayesian_dadp],
            realized_scenario_id=scenario_id,
            horizon_periods=3,
            dadp_state_grid_points=41,
            dadp_action_grid_points=21,
        ))
        dadp = result.policy_results[0]

        assert dadp.status == "optimal"
        # The MILP and grid-DP formulations can differ by a few micro-euros
        # after solver presolve; this is numerical noise, not a policy gap.
        assert dadp.costs.total == pytest.approx(exact.total_cost, abs=1e-4)
        assert dadp.final_energy_mwh_by_storage == pytest.approx(exact.final_energy_mwh_by_storage)

    expected_from_paths = (
        .95 * exact_paths["normal"].total_cost
        + .05 * exact_paths["stress"].total_cost
    )
    assert benchmark.optimal_expected_cost == pytest.approx(expected_from_paths)
    assert exact_paths["normal"].total_cost == pytest.approx(440)
    assert exact_paths["stress"].total_cost == pytest.approx(772.2210526315789)
    assert exact_paths["stress"].steps[1].scenario_probabilities["stress"] == pytest.approx(1)

    stress_charge = {
        action.storage_id: action.charge_power_mw
        for action in exact_paths["stress"].steps[1].actions
    }
    stress_discharge = {
        action.storage_id: action.discharge_power_mw
        for action in exact_paths["stress"].steps[2].actions
    }
    assert stress_charge == pytest.approx({"reservoir": 10, "battery": 4 / .95})
    assert stress_discharge == pytest.approx({"reservoir": 8 * .8, "battery": 4 * .95})


def test_joint_dp_exposes_dadp_overvaluation_when_assets_compete_for_demand():
    source = two_storage_bayesian_dadp_project()
    # Combined storage output now exceeds the future load. Independent value
    # functions can value the same demand twice, while the joint state cannot.
    source.demand_mwh[2] = 6.2
    exact = TwoAssetJointDPBenchmark(source, state_grid_points=9).evaluate_path("stress")
    trained = BayesianDADPPolicy.train(
        source,
        state_grid_points=41,
        action_grid_points=21,
        coordination_iterations=80,
    )
    uncoordinated_result = simulate(source, EnergySimulationRequest(
        policies=[EnergyPlanningMode.bayesian_dadp],
        realized_scenario_id="stress",
        horizon_periods=3,
        dadp_state_grid_points=41,
        dadp_action_grid_points=21,
        dadp_coordination_iterations=0,
    ))
    coordinated_result = simulate(source, EnergySimulationRequest(
        policies=[EnergyPlanningMode.bayesian_dadp],
        realized_scenario_id="stress",
        horizon_periods=3,
        dadp_state_grid_points=41,
        dadp_action_grid_points=21,
        dadp_coordination_iterations=80,
    ))
    uncoordinated = uncoordinated_result.policy_results[0]
    coordinated = coordinated_result.policy_results[0]

    assert exact.total_cost == pytest.approx(467.22105263157897)
    assert trained.values.dual_lower_bounds["stress"] <= exact.total_cost
    assert exact.total_cost - trained.values.dual_lower_bounds["stress"] < 1
    assert trained.values.maximum_balance_residual_mwh["stress"] < 1e-8
    assert {
        storage_id: stages[2]
        for storage_id, stages in trained.values.target_energy_by_stage["stress"].items()
    } == pytest.approx({"reservoir": 3, "battery": 4})
    assert uncoordinated.costs.total == pytest.approx(588.421052631579)
    assert coordinated.costs.total == pytest.approx(exact.total_cost)
    assert uncoordinated.costs.total - coordinated.costs.total == pytest.approx(121.2)

    exact_charge = {
        action.storage_id: action.charge_power_mw
        for action in exact.steps[1].actions
    }
    uncoordinated_charge = {
        action.storage_id: action.applied_charge_power_mw
        for action in uncoordinated.steps[1].storage_steps
    }
    coordinated_charge = {
        action.storage_id: action.applied_charge_power_mw
        for action in coordinated.steps[1].storage_steps
    }
    assert exact_charge == pytest.approx({"reservoir": 3.75, "battery": 4 / .95})
    assert uncoordinated_charge == pytest.approx({"reservoir": 10, "battery": 4 / .95})
    assert coordinated_charge == pytest.approx(exact_charge)


def test_bayesian_dadp_is_available_through_the_energy_run_api():
    with TestClient(app) as client:
        project_id = client.get("/api/energy/projects").json()[0]["id"]
        response = client.post(f"/api/energy/projects/{project_id}/runs", json={
            "mode": "bayesian_dadp",
            "current_period": 0,
            "dadp_state_grid_points": 9,
            "dadp_action_grid_points": 5,
        })
        assert response.status_code == 202
        run_id = response.json()["id"]
        for _ in range(120):
            run = client.get(f"/api/energy/runs/{run_id}").json()
            if run["status"] not in {"queued", "running"}:
                break
            sleep(.05)

    assert run["status"] == "optimal"
    assert run["result"]["planning_mode"] == "bayesian_dadp"
    assert run["result"]["diagnostics"]["policy"] == "bayesian_dadp"
    assert run["result"]["recommended_action"]["period"] == 0
