"""Univariate, scenario-specific storage value approximations.

Each asset is separated with a deterministic coordination-price process. The
state and action spaces are discretized deliberately in this first research
implementation; the online portfolio MILP restores the shared balance and
binary operating decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...schemas import EnergyProject, StorageAsset
from .coordination import learn_coordination
from .scarcity_cuts import PortfolioValueCut, train_portfolio_cuts


@dataclass(frozen=True)
class AssetValueFunction:
    storage_id: str
    scenario_id: str
    energy_grid_mwh: np.ndarray
    values_by_stage: np.ndarray

    def value(self, stage: int, energy_mwh: float) -> float:
        stage = min(max(stage, 0), self.values_by_stage.shape[0] - 1)
        return float(np.interp(energy_mwh, self.energy_grid_mwh, self.values_by_stage[stage]))

    def marginal_energy_value(self, stage: int, energy_mwh: float) -> float:
        """Return the nonnegative opportunity value, -dV/dE, near a state."""
        stage = min(max(stage, 0), self.values_by_stage.shape[0] - 1)
        grid = self.energy_grid_mwh
        values = self.values_by_stage[stage]
        index = int(np.searchsorted(grid, energy_mwh))
        left = max(0, min(index - 1, len(grid) - 2))
        slope = (values[left + 1] - values[left]) / (grid[left + 1] - grid[left])
        return max(0.0, float(-slope))


@dataclass(frozen=True)
class DADPValueLibrary:
    functions: dict[tuple[str, str], AssetValueFunction]
    coordination_prices: dict[str, list[float]]
    target_energy_by_stage: dict[str, dict[str, list[float]]]
    dual_lower_bounds: dict[str, float]
    maximum_balance_residual_mwh: dict[str, float]
    portfolio_cuts_by_scenario_and_stage: dict[
        str, dict[int, tuple[PortfolioValueCut, ...]]
    ]
    state_grid_points: int
    action_grid_points: int
    coordination_iterations: int

    def portfolio_cuts(
        self, project: EnergyProject, stage: int
    ) -> dict[str, list[dict[str, object]]] | None:
        if (
            len(project.storages) > 1
            and self.coordination_iterations > 0
            and 1 <= stage < project.number_of_periods
        ):
            for scenario in project.scenarios:
                scenario_stages = self.portfolio_cuts_by_scenario_and_stage.setdefault(
                    scenario.id, {}
                )
                if stage not in scenario_stages:
                    scenario_stages.update(
                        train_portfolio_cuts(
                            project,
                            scenario,
                            self.target_energy_by_stage[scenario.id],
                            {
                                stage: sum(
                                    self.functions[(storage.id, scenario.id)].value(
                                        stage, storage.energy_capacity_mwh
                                    )
                                    for storage in project.storages
                                )
                            },
                            stages=(stage,),
                        )
                    )
        cuts = {
            scenario_id: [cut.as_model_data() for cut in stages.get(stage, ())]
            for scenario_id, stages in self.portfolio_cuts_by_scenario_and_stage.items()
        }
        return cuts if any(cuts.values()) else None

    def continuation_values(
        self,
        stage: int,
        energies_mwh: dict[str, float],
        probabilities: dict[str, float],
    ) -> dict[str, float]:
        values_by_scenario = self.continuation_values_by_scenario(stage, energies_mwh)
        storage_ids = {storage_id for storage_id, _ in self.functions}
        return {
            storage_id: sum(
                probability * values_by_scenario[scenario_id][storage_id]
                for scenario_id, probability in probabilities.items()
            )
            for storage_id in storage_ids
        }

    def continuation_values_by_scenario(
        self,
        stage: int,
        energies_mwh: dict[str, float],
    ) -> dict[str, dict[str, float]]:
        """Return each scenario's marginal continuation value by asset."""
        scenario_ids = {scenario_id for _, scenario_id in self.functions}
        storage_ids = {storage_id for storage_id, _ in self.functions}
        return {
            scenario_id: {
                storage_id: self.functions[(storage_id, scenario_id)].marginal_energy_value(
                    stage, energies_mwh[storage_id]
                )
                for storage_id in storage_ids
            }
            for scenario_id in scenario_ids
        }

    def continuation_curves(
        self,
        stage: int,
    ) -> dict[str, dict[str, dict[str, list[float]]]]:
        """Return scenario/asset value curves for an exact SOS2-style MILP embedding."""
        curves: dict[str, dict[str, dict[str, list[float]]]] = {}
        for (storage_id, scenario_id), function in self.functions.items():
            bounded_stage = min(max(stage, 0), function.values_by_stage.shape[0] - 1)
            curves.setdefault(scenario_id, {})[storage_id] = {
                "energy_grid_mwh": function.energy_grid_mwh.tolist(),
                "cost": function.values_by_stage[bounded_stage].tolist(),
            }
        return curves

    def continuation_targets(
        self,
        stage: int,
        probabilities: dict[str, float],
    ) -> dict[str, float]:
        if not self.target_energy_by_stage:
            return {}
        storage_ids = next(iter(self.target_energy_by_stage.values())).keys()
        return {
            storage_id: sum(
                probability * self.target_energy_by_stage[scenario_id][storage_id][stage]
                for scenario_id, probability in probabilities.items()
            )
            for storage_id in storage_ids
        }


def train_value_library(
    project: EnergyProject,
    *,
    state_grid_points: int = 21,
    action_grid_points: int = 11,
    coordination_iterations: int = 80,
) -> DADPValueLibrary:
    """Compute independent asset value functions for every scenario.

    The scenario-adjusted grid import price initializes a projected subgradient
    method. For portfolios, the method improves the shared-balance multiplier
    and recovers an averaged primal energy trajectory for online coordination.
    """
    if not project.scenarios:
        raise ValueError("the Bayesian DADP policy requires at least one configured energy scenario")
    functions: dict[tuple[str, str], AssetValueFunction] = {}
    prices: dict[str, list[float]] = {}
    targets: dict[str, dict[str, list[float]]] = {}
    lower_bounds: dict[str, float] = {}
    residuals: dict[str, float] = {}
    portfolio_cuts: dict[str, dict[int, tuple[PortfolioValueCut, ...]]] = {}
    for scenario in project.scenarios:
        if len(project.storages) > 1 and coordination_iterations > 0:
            coordination = learn_coordination(
                project,
                scenario,
                # Dual learning needs a stable allocation signal rather than
                # the finer value-function surface. A small fixed ceiling
                # keeps offline iteration inexpensive and reproducible.
                state_grid_points=min(state_grid_points, 9),
                action_grid_points=min(action_grid_points, 9),
                iterations=coordination_iterations,
            )
            price_process = coordination.prices
            targets[scenario.id] = coordination.target_energy_by_stage
            lower_bounds[scenario.id] = coordination.dual_lower_bound
            residuals[scenario.id] = coordination.maximum_balance_residual_mwh
        else:
            price_process = [
                project.grid_import_price_per_mwh[t] * scenario.price_multiplier[t]
                for t in range(project.number_of_periods)
            ]
        prices[scenario.id] = price_process
        for index, storage in enumerate(project.storages):
            inflows = scenario.natural_inflow_mwh_by_storage.get(
                storage.id,
                scenario.natural_inflow_mwh if index == 0 else [0.0] * project.number_of_periods,
            )
            functions[(storage.id, scenario.id)] = _train_asset(
                project, storage, scenario.id, price_process, inflows,
                state_grid_points, action_grid_points,
            )
    return DADPValueLibrary(
        functions, prices, targets, lower_bounds, residuals, portfolio_cuts,
        state_grid_points, action_grid_points, coordination_iterations,
    )


def _train_asset(
    project: EnergyProject,
    storage: StorageAsset,
    scenario_id: str,
    prices: list[float],
    inflows: list[float],
    state_grid_points: int,
    action_grid_points: int,
) -> AssetValueFunction:
    grid = np.linspace(storage.minimum_energy_mwh, storage.energy_capacity_mwh, state_grid_points)
    values = np.full((project.number_of_periods + 1, state_grid_points), np.inf, dtype=float)
    terminal_value = project.terminal_value_for_storage(storage)
    terminal_penalty = project.shortage_penalty_per_mwh * max(1.0, storage.energy_capacity_mwh)
    values[-1] = np.where(
        grid + 1e-9 >= storage.terminal_energy_minimum_mwh,
        -terminal_value * grid,
        terminal_penalty + (storage.terminal_energy_minimum_mwh - grid) * project.shortage_penalty_per_mwh,
    )
    # Candidate next states induce a continuous charge, discharge, or spill
    # action. This avoids artificial flat spots when the energy grid is finer
    # than a separately discretized power grid.
    candidate_next_states = np.linspace(
        storage.minimum_energy_mwh,
        storage.energy_capacity_mwh,
        max(state_grid_points, action_grid_points),
    )
    hours = project.interval_hours
    for t in range(project.number_of_periods - 1, -1, -1):
        for state_index, energy in enumerate(grid):
            best = float("inf")
            available_energy = energy + inflows[t]
            for next_energy in candidate_next_states:
                charge = discharge = spill = 0.0
                if next_energy >= available_energy:
                    charge = (next_energy - available_energy) / storage.charge_efficiency / hours
                    if charge > storage.maximum_charge_power_mw + 1e-9:
                        continue
                else:
                    required_reduction = available_energy - next_energy
                    withdrawal = min(
                        required_reduction,
                        storage.maximum_discharge_power_mw * hours / storage.discharge_efficiency,
                    )
                    discharge = withdrawal * storage.discharge_efficiency / hours
                    spill = required_reduction - withdrawal
                    if spill > inflows[t] + 1e-9:
                        continue
                if next_energy < storage.minimum_energy_mwh - 1e-9:
                    continue
                stage_cost = (
                    charge * hours * storage.variable_charge_cost_per_mwh
                    + discharge * hours * storage.variable_discharge_cost_per_mwh
                    + prices[t] * (charge - discharge) * hours
                    + spill * project.spill_penalty_per_mwh
                )
                continuation = float(np.interp(next_energy, grid, values[t + 1]))
                best = min(best, stage_cost + continuation)
            values[t, state_index] = best
    return AssetValueFunction(storage.id, scenario_id, grid, values)
