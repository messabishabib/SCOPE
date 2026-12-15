"""Dual-price learning and ergodic primal recovery for asset DPs.

The shared one-bus balance is relaxed with one deterministic multiplier per
period and scenario. Projected subgradient ascent improves the multiplier. As
linear storage subproblems can be indifferent at the optimal price, feasible
primal guidance is recovered by averaging their energy trajectories after a
burn-in period.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, sqrt

import numpy as np

from ...schemas import EnergyProject, EnergyScenario, StorageAsset


@dataclass(frozen=True)
class CoordinationResult:
    prices: list[float]
    target_energy_by_stage: dict[str, list[float]]
    dual_lower_bound: float
    maximum_balance_residual_mwh: float
    iterations: int


@dataclass(frozen=True)
class _AssetTrajectory:
    energy_by_stage: list[float]
    charge_power: list[float]
    discharge_power: list[float]
    objective: float


def learn_coordination(
    project: EnergyProject,
    scenario: EnergyScenario,
    *,
    state_grid_points: int,
    action_grid_points: int,
    iterations: int,
) -> CoordinationResult:
    """Maximize the deterministic Lagrangian dual for one scenario."""
    import_prices = np.asarray([
        project.grid_import_price_per_mwh[t] * scenario.price_multiplier[t]
        for t in range(project.number_of_periods)
    ], dtype=float)
    export_prices = np.asarray([
        project.grid_export_price_per_mwh[t] * scenario.price_multiplier[t]
        for t in range(project.number_of_periods)
    ], dtype=float)
    lower_bounds = (
        export_prices.copy()
        if project.grid_export_capacity_mw is None
        else np.zeros(project.number_of_periods)
    )
    upper_bounds = (
        np.minimum(import_prices, project.shortage_penalty_per_mwh)
        if project.grid_import_capacity_mw is None
        else np.full(project.number_of_periods, project.shortage_penalty_per_mwh)
    )
    prices = import_prices.copy()
    average_prices = np.zeros_like(prices)
    average_energy = {
        storage.id: np.zeros(project.number_of_periods + 1, dtype=float)
        for storage in project.storages
    }
    average_residual = np.zeros(project.number_of_periods, dtype=float)
    samples = 0
    burn_in = max(1, iterations // 2)
    best_dual = -inf

    for iteration in range(1, iterations + 1):
        trajectories = [
            _solve_asset_trajectory(
                project,
                storage,
                scenario,
                storage_index,
                prices.tolist(),
                state_grid_points,
                action_grid_points,
            )
            for storage_index, storage in enumerate(project.storages)
        ]
        best_dual = max(
            best_dual,
            _dual_value(project, scenario, prices, import_prices, export_prices, trajectories),
        )
        residual = _balance_residual(
            project, scenario, prices, import_prices, export_prices, trajectories
        )
        if iteration > burn_in:
            samples += 1
            average_prices += prices
            average_residual += residual
            for storage, trajectory in zip(project.storages, trajectories):
                average_energy[storage.id] += np.asarray(trajectory.energy_by_stage)

        for period in range(project.number_of_periods):
            price_range = max(upper_bounds[period] - lower_bounds[period], 1.0)
            flow_scale = max(
                1.0,
                project.demand_mwh[period] * scenario.demand_multiplier[period]
                + project.renewable_generation_mwh[period] * scenario.renewable_multiplier[period]
                + sum(
                    (storage.maximum_charge_power_mw + storage.maximum_discharge_power_mw)
                    * project.interval_hours
                    for storage in project.storages
                ),
            )
            step = price_range / flow_scale / sqrt(iteration)
            prices[period] = np.clip(
                prices[period] + step * residual[period],
                lower_bounds[period],
                upper_bounds[period],
            )

    if samples == 0:
        samples = 1
        average_prices = prices
        final_trajectories = [
            _solve_asset_trajectory(
                project, storage, scenario, index, prices.tolist(),
                state_grid_points, action_grid_points,
            )
            for index, storage in enumerate(project.storages)
        ]
        for storage, trajectory in zip(project.storages, final_trajectories):
            average_energy[storage.id] = np.asarray(trajectory.energy_by_stage)

    return CoordinationResult(
        prices=(average_prices / samples).tolist(),
        target_energy_by_stage={
            storage_id: (values / samples).tolist()
            for storage_id, values in average_energy.items()
        },
        dual_lower_bound=float(best_dual),
        maximum_balance_residual_mwh=float(np.max(np.abs(average_residual / samples))),
        iterations=iterations,
    )


def _solve_asset_trajectory(
    project: EnergyProject,
    storage: StorageAsset,
    scenario: EnergyScenario,
    storage_index: int,
    prices: list[float],
    state_grid_points: int,
    action_grid_points: int,
) -> _AssetTrajectory:
    grid = np.linspace(storage.minimum_energy_mwh, storage.energy_capacity_mwh, state_grid_points)
    candidates = np.linspace(
        storage.minimum_energy_mwh,
        storage.energy_capacity_mwh,
        max(state_grid_points, action_grid_points),
    )
    values = np.full((project.number_of_periods + 1, state_grid_points), np.inf)
    terminal_value = project.terminal_value_for_storage(storage)
    values[-1] = np.where(
        grid + 1e-9 >= storage.terminal_energy_minimum_mwh,
        -terminal_value * grid,
        np.inf,
    )
    inflows = scenario.natural_inflow_mwh_by_storage.get(
        storage.id,
        scenario.natural_inflow_mwh
        if storage_index == 0
        else [0.0] * project.number_of_periods,
    )

    for period in range(project.number_of_periods - 1, -1, -1):
        for state_index, energy in enumerate(grid):
            choice = _best_transition(
                project, storage, period, energy, inflows[period], prices[period],
                grid, candidates, values[period + 1],
            )
            values[period, state_index] = choice[0]

    energy = storage.initial_energy_mwh
    energy_by_stage = [energy]
    charge_power: list[float] = []
    discharge_power: list[float] = []
    objective = 0.0
    for period in range(project.number_of_periods):
        value, next_energy, charge, discharge, spill = _best_transition(
            project, storage, period, energy, inflows[period], prices[period],
            grid, candidates, values[period + 1],
        )
        if value == inf:
            raise RuntimeError(f"asset DP is infeasible for {storage.id} at period {period}")
        stage_cost = (
            charge * project.interval_hours * storage.variable_charge_cost_per_mwh
            + discharge * project.interval_hours * storage.variable_discharge_cost_per_mwh
            + prices[period] * (charge - discharge) * project.interval_hours
            + spill * project.spill_penalty_per_mwh
        )
        objective += stage_cost
        energy = next_energy
        energy_by_stage.append(energy)
        charge_power.append(charge)
        discharge_power.append(discharge)
    objective -= terminal_value * energy
    return _AssetTrajectory(energy_by_stage, charge_power, discharge_power, objective)


def _best_transition(
    project: EnergyProject,
    storage: StorageAsset,
    period: int,
    energy: float,
    inflow: float,
    price: float,
    grid: np.ndarray,
    candidates: np.ndarray,
    continuation_values: np.ndarray,
) -> tuple[float, float, float, float, float]:
    best = (inf, energy, 0.0, 0.0, 0.0)
    available = energy + inflow
    hours = project.interval_hours
    for next_energy in candidates:
        charge = discharge = spill = 0.0
        if next_energy >= available:
            charge = (next_energy - available) / storage.charge_efficiency / hours
            if charge > storage.maximum_charge_power_mw + 1e-9:
                continue
        else:
            reduction = available - next_energy
            withdrawal = min(
                reduction,
                storage.maximum_discharge_power_mw * hours / storage.discharge_efficiency,
            )
            discharge = withdrawal * storage.discharge_efficiency / hours
            spill = reduction - withdrawal
            if spill > inflow + 1e-9:
                continue
        stage_cost = (
            charge * hours * storage.variable_charge_cost_per_mwh
            + discharge * hours * storage.variable_discharge_cost_per_mwh
            + price * (charge - discharge) * hours
            + spill * project.spill_penalty_per_mwh
        )
        continuation = float(np.interp(next_energy, grid, continuation_values))
        candidate = stage_cost + continuation
        if candidate < best[0] - 1e-9:
            best = (candidate, float(next_energy), charge, discharge, spill)
    return best


def _balance_residual(
    project: EnergyProject,
    scenario: EnergyScenario,
    prices: np.ndarray,
    import_prices: np.ndarray,
    export_prices: np.ndarray,
    trajectories: list[_AssetTrajectory],
) -> np.ndarray:
    residual = np.zeros(project.number_of_periods)
    hours = project.interval_hours
    for period in range(project.number_of_periods):
        demand = project.demand_mwh[period] * scenario.demand_multiplier[period]
        renewable = project.renewable_generation_mwh[period] * scenario.renewable_multiplier[period]
        net_load = demand - renewable + hours * sum(
            item.charge_power[period] - item.discharge_power[period]
            for item in trajectories
        )
        grid_import = 0.0
        grid_export = 0.0
        import_capacity = (
            inf
            if project.grid_import_capacity_mw is None
            else project.grid_import_capacity_mw
            * _availability(project, scenario, period, import_side=True)
            * hours
        )
        export_capacity = (
            inf
            if project.grid_export_capacity_mw is None
            else project.grid_export_capacity_mw
            * _availability(project, scenario, period, import_side=False)
            * hours
        )
        if prices[period] > import_prices[period] + 1e-9:
            grid_import = import_capacity
        elif prices[period] >= import_prices[period] - 1e-9 and net_load > 0:
            grid_import = min(net_load, import_capacity)
        if prices[period] < export_prices[period] - 1e-9:
            grid_export = export_capacity
        elif prices[period] <= export_prices[period] + 1e-9 and net_load < 0:
            grid_export = min(-net_load, export_capacity)
        balance = net_load + grid_export - grid_import
        if prices[period] >= project.shortage_penalty_per_mwh - 1e-9 and balance > 0:
            balance = 0.0
        if prices[period] <= 1e-9 and balance < 0:
            balance += min(-balance, renewable)
        residual[period] = balance
    return residual


def _dual_value(
    project: EnergyProject,
    scenario: EnergyScenario,
    prices: np.ndarray,
    import_prices: np.ndarray,
    export_prices: np.ndarray,
    trajectories: list[_AssetTrajectory],
) -> float:
    value = sum(item.objective for item in trajectories)
    hours = project.interval_hours
    for period in range(project.number_of_periods):
        demand = project.demand_mwh[period] * scenario.demand_multiplier[period]
        renewable = project.renewable_generation_mwh[period] * scenario.renewable_multiplier[period]
        value += prices[period] * (demand - renewable)
        if project.grid_import_capacity_mw is not None:
            capacity = (
                project.grid_import_capacity_mw
                * _availability(project, scenario, period, import_side=True)
                * hours
            )
            value += min(0.0, (import_prices[period] - prices[period]) * capacity)
        if project.grid_export_capacity_mw is not None:
            capacity = (
                project.grid_export_capacity_mw
                * _availability(project, scenario, period, import_side=False)
                * hours
            )
            value += min(0.0, (prices[period] - export_prices[period]) * capacity)
    return float(value)


def _availability(
    project: EnergyProject,
    scenario: EnergyScenario,
    period: int,
    *,
    import_side: bool,
) -> float:
    scenario_values = (
        scenario.grid_import_availability
        if import_side
        else scenario.grid_export_availability
    )
    project_values = (
        project.grid_import_availability
        if import_side
        else project.grid_export_availability
    )
    return scenario_values[period] if scenario_values else project_values[period]
