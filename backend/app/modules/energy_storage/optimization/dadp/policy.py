"""Coordinated online policy using Bayesian-weighted DADP values."""

from __future__ import annotations

from dataclasses import dataclass

from ...schemas import EnergyOptimizationResult, EnergyPlanningMode, EnergyProject
from ..stochastic.solve import solve as solve_stochastic
from .beliefs import normalized_probabilities, update_probabilities
from .value_functions import DADPValueLibrary, train_value_library


@dataclass
class BayesianDADPPolicy:
    project: EnergyProject
    values: DADPValueLibrary
    probabilities: dict[str, float]
    observation_std_fraction: float = 0.10

    @classmethod
    def train(
        cls,
        project: EnergyProject,
        *,
        probabilities: dict[str, float] | None = None,
        state_grid_points: int = 21,
        action_grid_points: int = 11,
        coordination_iterations: int = 80,
        coordination_method: str = "subgradient",
        adaptive_portfolio_cuts: bool = False,
        reuse_recourse_solver: bool = False,
        observation_std_fraction: float = 0.10,
    ) -> "BayesianDADPPolicy":
        return cls(
            project=project,
            values=train_value_library(
                project,
                state_grid_points=state_grid_points,
                action_grid_points=action_grid_points,
                coordination_iterations=coordination_iterations,
                coordination_method=coordination_method,
                adaptive_portfolio_cuts=adaptive_portfolio_cuts,
                reuse_recourse_solver=reuse_recourse_solver,
            ),
            probabilities=normalized_probabilities(project, probabilities),
            observation_std_fraction=observation_std_fraction,
        )

    def solve_period(
        self,
        period: int,
        current_energies_mwh: dict[str, float],
        *,
        time_limit_seconds: int = 60,
    ) -> EnergyOptimizationResult:
        if not 0 <= period < self.project.number_of_periods:
            raise ValueError("period is outside the project horizon")
        continuation_values_by_scenario = self.values.continuation_values_by_scenario(
            period + 1, current_energies_mwh
        )
        continuation_curves_by_scenario = self.values.continuation_curves(period + 1)
        portfolio_cuts_by_scenario = self.values.portfolio_cuts(
            self.project, period + 1, current_energies_mwh
        )
        continuation_targets = self.values.continuation_targets(
            period + 1, self.probabilities
        )
        # Ergodic primal recovery supplies the desired energy allocation. A
        # tiny value bias resolves the linear-DP indifference at an optimal
        # dual price, while the recovered target caps excessive charging.
        for storage in self.project.storages:
            target = continuation_targets.get(storage.id)
            if target is not None and target > current_energies_mwh[storage.id] + 1e-9:
                for scenario in self.project.scenarios:
                    charge_break_even = (
                        self.project.grid_import_price_per_mwh[period]
                        * scenario.price_multiplier[period]
                        + storage.variable_charge_cost_per_mwh
                    ) / storage.charge_efficiency
                    marginal_value = continuation_values_by_scenario[scenario.id][storage.id]
                    value_bias = max(
                        0.0, charge_break_even + 1e-4 - marginal_value
                    )
                    continuation_values_by_scenario[scenario.id][storage.id] = (
                        marginal_value + value_bias
                    )
                    curve = continuation_curves_by_scenario[scenario.id][storage.id]
                    curve["cost"] = [
                        cost - value_bias * energy
                        for energy, cost in zip(
                            curve["energy_grid_mwh"], curve["cost"]
                        )
                    ]
        continuation_values = {
            storage.id: sum(
                self.probabilities[scenario.id]
                * continuation_values_by_scenario[scenario.id][storage.id]
                for scenario in self.project.scenarios
            )
            for storage in self.project.storages
        }
        one_period = _one_period_project(
            self.project, period, current_energies_mwh,
            self.probabilities,
            # Ergodic targets are useful guardrails for separable curves, but
            # they can truncate a coupled scarcity cut's preferred portfolio
            # allocation.  The cut envelope already supplies that guardrail.
            {} if portfolio_cuts_by_scenario is not None else continuation_targets,
        )
        result = solve_stochastic(
            one_period,
            time_limit_seconds,
            commitment_periods=1,
            continuation_curves_by_scenario=continuation_curves_by_scenario,
            portfolio_cuts_by_scenario=portfolio_cuts_by_scenario,
        )
        result.planning_mode = EnergyPlanningMode.bayesian_dadp
        result.start_period = period
        # The one-period MILP uses the approximate continuation value as a
        # terminal credit to rank actions.  That surrogate can legitimately be
        # negative, but it is not an incurred system cost and must not be
        # reported as one.  Keep it for auditability and expose the actual
        # current-stage operating cost through the ordinary cost breakdown.
        surrogate_objective = result.objective_value
        continuation_credit = result.costs.terminal_value
        continuation_credit_by_storage = dict(result.costs.terminal_value_by_storage)
        current_stage_cost = result.costs.total + continuation_credit
        result.costs.terminal_value = 0.0
        result.costs.terminal_value_by_storage = {
            storage.id: 0.0 for storage in self.project.storages
        }
        result.costs.total = current_stage_cost
        result.diagnostics.update({
            "policy": "bayesian_dadp",
            "reported_cost_basis": "current-stage operating cost excluding approximate continuation value",
            "dadp_surrogate_objective_value": surrogate_objective,
            "dadp_continuation_credit": continuation_credit,
            "dadp_continuation_credit_by_storage": continuation_credit_by_storage,
            "scenario_probabilities": dict(self.probabilities),
            "continuation_value_per_mwh_by_storage": continuation_values,
            "continuation_value_per_mwh_by_scenario": continuation_values_by_scenario,
            "continuation_value_approximation": "scenario-specific piecewise linear value curves",
            "portfolio_scarcity_cuts": (
                {
                    scenario_id: len(cuts)
                    for scenario_id, cuts in portfolio_cuts_by_scenario.items()
                }
                if portfolio_cuts_by_scenario is not None
                else {}
            ),
            "dadp_state_grid_points": self.values.state_grid_points,
            "dadp_action_grid_points": self.values.action_grid_points,
            "dadp_coordination_iterations": self.values.coordination_iterations,
            "dadp_coordination_method": self.values.coordination_method,
            "dadp_adaptive_portfolio_cuts": self.values.adaptive_portfolio_cuts,
            "dadp_reuse_recourse_solver": self.values.reuse_recourse_solver,
            "dadp_coordination_selected_window": (
                list(self.values.coordination_selected_window)
                if self.values.coordination_selected_window is not None
                else None
            ),
            "dadp_coordination_grid_points": min(self.values.state_grid_points, 9),
            "coordination_price_process": "projected dual ascent with ergodic primal recovery",
            "scenario_coordination_prices": self.values.coordination_prices,
            "continuation_target_mwh_by_storage": continuation_targets,
            "scenario_dual_lower_bounds": self.values.dual_lower_bounds,
            "scenario_maximum_balance_residual_mwh": self.values.maximum_balance_residual_mwh,
            "value_function_structure": "sum of univariate asset/scenario value approximations",
            "online_decision_structure": (
                "common storage action with scenario-specific grid, shortage, spillage, "
                "state, operating cost, and continuation value"
            ),
        })
        return result

    def observe(
        self,
        period: int,
        *,
        demand_mwh: float,
        renewable_mwh: float,
        import_price_per_mwh: float,
        inflow_mwh_by_storage: dict[str, float] | None = None,
    ) -> dict[str, float]:
        self.probabilities = update_probabilities(
            self.project,
            self.probabilities,
            period,
            observed_demand_mwh=demand_mwh,
            observed_renewable_mwh=renewable_mwh,
            observed_import_price_per_mwh=import_price_per_mwh,
            observed_inflow_mwh_by_storage=inflow_mwh_by_storage,
            observation_std_fraction=self.observation_std_fraction,
        )
        return dict(self.probabilities)


def solve(
    project: EnergyProject,
    period: int,
    current_energies_mwh: dict[str, float],
    *,
    probabilities: dict[str, float] | None = None,
    time_limit_seconds: int = 60,
    state_grid_points: int = 21,
    action_grid_points: int = 11,
    coordination_iterations: int = 80,
    coordination_method: str = "subgradient",
    adaptive_portfolio_cuts: bool = False,
    reuse_recourse_solver: bool = False,
    observation_std_fraction: float = 0.10,
) -> EnergyOptimizationResult:
    policy = BayesianDADPPolicy.train(
        project,
        probabilities=probabilities,
        state_grid_points=state_grid_points,
        action_grid_points=action_grid_points,
        coordination_iterations=coordination_iterations,
        coordination_method=coordination_method,
        adaptive_portfolio_cuts=adaptive_portfolio_cuts,
        reuse_recourse_solver=reuse_recourse_solver,
        observation_std_fraction=observation_std_fraction,
    )
    return policy.solve_period(period, current_energies_mwh, time_limit_seconds=time_limit_seconds)


def _one_period_project(
    project: EnergyProject,
    period: int,
    current_energies: dict[str, float],
    probabilities: dict[str, float],
    continuation_targets: dict[str, float],
) -> EnergyProject:
    payload = project.model_dump(mode="json")
    payload["number_of_periods"] = 1
    payload["demand_mwh"] = [project.demand_mwh[period]]
    payload["renewable_generation_mwh"] = [project.renewable_generation_mwh[period]]
    payload["grid_import_price_per_mwh"] = [project.grid_import_price_per_mwh[period]]
    payload["grid_export_price_per_mwh"] = [project.grid_export_price_per_mwh[period]]
    payload["grid_import_availability"] = [project.grid_import_availability[period]]
    payload["grid_export_availability"] = [project.grid_export_availability[period]]
    payload["scenarios"] = [
        {
            **scenario.model_dump(mode="json"),
            "probability": probabilities[scenario.id],
            "demand_multiplier": [scenario.demand_multiplier[period]],
            "renewable_multiplier": [scenario.renewable_multiplier[period]],
            "price_multiplier": [scenario.price_multiplier[period]],
            "grid_import_availability": (
                [scenario.grid_import_availability[period]]
                if scenario.grid_import_availability
                else []
            ),
            "grid_export_availability": (
                [scenario.grid_export_availability[period]]
                if scenario.grid_export_availability
                else []
            ),
            "natural_inflow_mwh": [scenario.natural_inflow_mwh[period]],
            "natural_inflow_mwh_by_storage": {
                storage_id: [values[period]]
                for storage_id, values in scenario.natural_inflow_mwh_by_storage.items()
            },
        }
        for scenario in project.scenarios
    ]
    for storage_index, (storage_payload, storage) in enumerate(zip(payload["storages"], project.storages)):
        storage_payload["initial_energy_mwh"] = current_energies[storage.id]
        storage_payload["terminal_energy_minimum_mwh"] = (
            storage.terminal_energy_minimum_mwh
            if period == project.number_of_periods - 1
            else storage.minimum_energy_mwh
        )
        # Scenario-specific DADP continuation coefficients are passed directly
        # to the stochastic one-period objective.
        storage_payload["terminal_energy_value_per_mwh"] = 0.0
        target = continuation_targets.get(storage.id)
        if target is not None:
            expected_inflow = sum(
                probabilities[scenario.id] * scenario.natural_inflow_mwh_by_storage.get(
                    storage.id,
                    scenario.natural_inflow_mwh
                    if storage_index == 0
                    else [0.0] * project.number_of_periods,
                )[period]
                for scenario in project.scenarios
            )
            charge_to_target = max(
                0.0,
                target - current_energies[storage.id] - expected_inflow,
            ) / storage.charge_efficiency / project.interval_hours
            storage_payload["maximum_charge_power_mw"] = min(
                storage.maximum_charge_power_mw,
                max(charge_to_target, 1e-9),
            )
    return EnergyProject.model_validate(payload)
