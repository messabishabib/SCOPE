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
    method: str = "subgradient"
    candidates: tuple[CoordinationCandidate, ...] = ()


@dataclass(frozen=True)
class CoordinationCandidate:
    """Feasible primal guidance recovered from one fixed iteration block."""

    iteration: int
    start_iteration: int
    prices: list[float]
    target_energy_by_stage: dict[str, list[float]]
    feasible_operating_cost: float
    maximum_balance_residual_mwh: float


@dataclass(frozen=True)
class _AssetTrajectory:
    energy_by_stage: list[float]
    charge_power: list[float]
    discharge_power: list[float]
    spilled_inflow: list[float]
    objective: float


def learn_coordination(
    project: EnergyProject,
    scenario: EnergyScenario,
    *,
    state_grid_points: int,
    action_grid_points: int,
    iterations: int,
    method: str = "subgradient",
) -> CoordinationResult:
    """Maximize the deterministic Lagrangian dual for one scenario."""
    if method not in {"subgradient", "polyak"}:
        raise ValueError(
            "coordination method must be 'subgradient' or 'polyak'"
        )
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
    block_prices = np.zeros_like(prices)
    block_energy = {
        storage.id: np.zeros(project.number_of_periods + 1, dtype=float)
        for storage in project.storages
    }
    block_charge = {
        storage.id: np.zeros(project.number_of_periods, dtype=float)
        for storage in project.storages
    }
    block_discharge = {
        storage.id: np.zeros(project.number_of_periods, dtype=float)
        for storage in project.storages
    }
    block_spill = {
        storage.id: np.zeros(project.number_of_periods, dtype=float)
        for storage in project.storages
    }
    block_residual = np.zeros(project.number_of_periods, dtype=float)
    block_samples = 0
    tail_prices = np.zeros_like(prices)
    tail_energy = {
        storage.id: np.zeros(project.number_of_periods + 1, dtype=float)
        for storage in project.storages
    }
    tail_charge = {
        storage.id: np.zeros(project.number_of_periods, dtype=float)
        for storage in project.storages
    }
    tail_discharge = {
        storage.id: np.zeros(project.number_of_periods, dtype=float)
        for storage in project.storages
    }
    tail_spill = {
        storage.id: np.zeros(project.number_of_periods, dtype=float)
        for storage in project.storages
    }
    tail_residual = np.zeros(project.number_of_periods, dtype=float)
    tail_samples = 0
    tail_start = max(1, iterations // 2 + 1)
    checkpoint_interval = 40
    candidates: list[CoordinationCandidate] = []
    best_dual = -inf
    best_primal = inf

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
        dual_value = _dual_value(
            project, scenario, prices, import_prices, export_prices, trajectories
        )
        if dual_value > best_dual + 1e-9:
            best_dual = dual_value
        residual = _balance_residual(
            project, scenario, prices, import_prices, export_prices, trajectories
        )
        current_primal = _feasible_operating_cost(
            project,
            scenario,
            {
                storage.id: np.asarray(trajectory.charge_power)
                for storage, trajectory in zip(project.storages, trajectories)
            },
            {
                storage.id: np.asarray(trajectory.discharge_power)
                for storage, trajectory in zip(project.storages, trajectories)
            },
            {
                storage.id: np.asarray(trajectory.spilled_inflow)
                for storage, trajectory in zip(project.storages, trajectories)
            },
            {
                storage.id: np.asarray(trajectory.energy_by_stage)
                for storage, trajectory in zip(project.storages, trajectories)
            },
            import_prices,
            export_prices,
        )
        best_primal = min(best_primal, current_primal)
        residual_norm_squared = float(np.dot(residual, residual))
        polyak_step = (
            0.5 * max(best_primal - dual_value, 0.0) / residual_norm_squared
            if method == "polyak"
            and best_primal < inf
            and residual_norm_squared > 1e-12
            else None
        )
        block_samples += 1
        block_prices += prices
        block_residual += residual
        for storage, trajectory in zip(project.storages, trajectories):
            block_energy[storage.id] += np.asarray(trajectory.energy_by_stage)
            block_charge[storage.id] += np.asarray(trajectory.charge_power)
            block_discharge[storage.id] += np.asarray(trajectory.discharge_power)
            block_spill[storage.id] += np.asarray(trajectory.spilled_inflow)

        if iteration >= tail_start:
            tail_samples += 1
            tail_prices += prices
            tail_residual += residual
            for storage, trajectory in zip(project.storages, trajectories):
                tail_energy[storage.id] += np.asarray(trajectory.energy_by_stage)
                tail_charge[storage.id] += np.asarray(trajectory.charge_power)
                tail_discharge[storage.id] += np.asarray(trajectory.discharge_power)
                tail_spill[storage.id] += np.asarray(trajectory.spilled_inflow)

        if iteration % checkpoint_interval == 0 or iteration == iterations:
            candidate_prices = block_prices / block_samples
            candidate_energy = {
                storage_id: values / block_samples
                for storage_id, values in block_energy.items()
            }
            candidates.append(CoordinationCandidate(
                iteration=iteration,
                start_iteration=iteration - block_samples + 1,
                prices=candidate_prices.tolist(),
                target_energy_by_stage={
                    storage_id: values.tolist()
                    for storage_id, values in candidate_energy.items()
                },
                feasible_operating_cost=_feasible_operating_cost(
                    project,
                    scenario,
                    {
                        storage.id: block_charge[storage.id] / block_samples
                        for storage in project.storages
                    },
                    {
                        storage.id: block_discharge[storage.id] / block_samples
                        for storage in project.storages
                    },
                    {
                        storage.id: block_spill[storage.id] / block_samples
                        for storage in project.storages
                    },
                    candidate_energy,
                    import_prices,
                    export_prices,
                ),
                maximum_balance_residual_mwh=float(
                    np.max(np.abs(block_residual / block_samples))
                ),
            ))
            block_prices.fill(0.0)
            block_residual.fill(0.0)
            for values in (*block_energy.values(), *block_charge.values(),
                           *block_discharge.values(), *block_spill.values()):
                values.fill(0.0)
            block_samples = 0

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
            if polyak_step is not None:
                step = min(polyak_step, step)
            update_origin = prices[period]
            prices[period] = np.clip(
                update_origin + step * residual[period],
                lower_bounds[period],
                upper_bounds[period],
            )

    # Preserve the original half-run ergodic average as a protected fallback.
    # Checkpoint blocks may improve stability, but must not silently discard a
    # smoother incumbent that was already used by the validated implementation.
    tail_energy_average = {
        storage_id: values / tail_samples
        for storage_id, values in tail_energy.items()
    }
    candidates.append(CoordinationCandidate(
        iteration=iterations,
        start_iteration=tail_start,
        prices=(tail_prices / tail_samples).tolist(),
        target_energy_by_stage={
            storage_id: values.tolist()
            for storage_id, values in tail_energy_average.items()
        },
        feasible_operating_cost=_feasible_operating_cost(
            project,
            scenario,
            {
                storage.id: tail_charge[storage.id] / tail_samples
                for storage in project.storages
            },
            {
                storage.id: tail_discharge[storage.id] / tail_samples
                for storage in project.storages
            },
            {
                storage.id: tail_spill[storage.id] / tail_samples
                for storage in project.storages
            },
            tail_energy_average,
            import_prices,
            export_prices,
        ),
        maximum_balance_residual_mwh=float(
            np.max(np.abs(tail_residual / tail_samples))
        ),
    ))

    # Keep the validated half-run ergodic average as the operational result.
    # The checkpoint candidates are exposed for research, but neither their
    # open-loop cost nor their balance residual reliably ranks online policy
    # quality across portfolio sizes.
    selected = candidates[-1]

    return CoordinationResult(
        prices=selected.prices,
        target_energy_by_stage=selected.target_energy_by_stage,
        dual_lower_bound=float(best_dual),
        maximum_balance_residual_mwh=selected.maximum_balance_residual_mwh,
        iterations=iterations,
        method=method,
        candidates=tuple(candidates),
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
    spilled_inflow: list[float] = []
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
        spilled_inflow.append(spill)
    objective -= terminal_value * energy
    return _AssetTrajectory(
        energy_by_stage, charge_power, discharge_power, spilled_inflow, objective
    )


def _feasible_operating_cost(
    project: EnergyProject,
    scenario: EnergyScenario,
    charge_by_storage: dict[str, np.ndarray],
    discharge_by_storage: dict[str, np.ndarray],
    spill_by_storage: dict[str, np.ndarray],
    energy_by_storage: dict[str, np.ndarray],
    import_prices: np.ndarray,
    export_prices: np.ndarray,
) -> float:
    """Score a recovered primal trajectory using only configured scenario data."""
    cost = 0.0
    hours = project.interval_hours
    for period in range(project.number_of_periods):
        demand = project.demand_mwh[period] * scenario.demand_multiplier[period]
        renewable = (
            project.renewable_generation_mwh[period]
            * scenario.renewable_multiplier[period]
        )
        net_load = demand - renewable + hours * sum(
            charge_by_storage[storage.id][period]
            - discharge_by_storage[storage.id][period]
            for storage in project.storages
        )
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
        if net_load >= 0.0:
            grid_import = min(net_load, import_capacity)
            shortage = net_load - grid_import
            grid_export = 0.0
        else:
            grid_import = shortage = 0.0
            grid_export = min(-net_load, export_capacity)
            # Only renewable production can be curtailed. A recovered block
            # that forces excess storage discharge is not system-feasible.
            if -net_load - grid_export > renewable + 1e-8:
                return inf
        cost += (
            grid_import * import_prices[period]
            - grid_export * export_prices[period]
            + shortage * project.shortage_penalty_per_mwh
        )
        for storage in project.storages:
            cost += (
                charge_by_storage[storage.id][period]
                * hours
                * storage.variable_charge_cost_per_mwh
                + discharge_by_storage[storage.id][period]
                * hours
                * storage.variable_discharge_cost_per_mwh
                + spill_by_storage[storage.id][period]
                * project.spill_penalty_per_mwh
            )
    cost -= sum(
        project.terminal_value_for_storage(storage)
        * energy_by_storage[storage.id][-1]
        for storage in project.storages
    )
    return float(cost)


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
    minimum_reachable = max(
        storage.minimum_energy_mwh,
        available
        - storage.maximum_discharge_power_mw * hours / storage.discharge_efficiency
        - inflow,
    )
    maximum_reachable = min(
        storage.energy_capacity_mwh,
        available
        + storage.charge_efficiency * storage.maximum_charge_power_mw * hours,
    )
    reachable_candidates = candidates[
        (candidates >= minimum_reachable - 1e-9)
        & (candidates <= maximum_reachable + 1e-9)
    ]
    local_candidates = np.unique(np.concatenate((
        reachable_candidates,
        np.asarray([
            minimum_reachable,
            maximum_reachable,
            min(max(available, minimum_reachable), maximum_reachable)
        ]),
    )))
    for next_energy in local_candidates:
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
