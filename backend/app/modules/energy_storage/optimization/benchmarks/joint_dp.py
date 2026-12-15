"""Grid-exact centralized dynamic-programming benchmark for two assets.

This module is deliberately research-only. It retains the full joint energy
state and therefore provides a small ground-truth problem against which the
separable Bayesian-DADP value approximation can be measured.

Scenario trajectories are persistent hypotheses. Exogenous quantities are
observed after each action. Scenarios with identical current observations stay
pooled; distinguishable observations update the posterior by exact Bayes
conditioning. Energy and actions are exact on the configured finite grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import inf, isclose

from ...schemas import EnergyProject, EnergyScenario, StorageAsset
from ..dadp.beliefs import normalized_probabilities


@dataclass(frozen=True)
class JointStorageAction:
    storage_id: str
    charge_power_mw: float
    discharge_power_mw: float


@dataclass(frozen=True)
class JointDPPathStep:
    period: int
    scenario_probabilities: dict[str, float]
    energy_start_mwh_by_storage: dict[str, float]
    energy_end_mwh_by_storage: dict[str, float]
    actions: tuple[JointStorageAction, JointStorageAction]
    period_cost: float


@dataclass(frozen=True)
class JointDPPathResult:
    realized_scenario_id: str
    total_cost: float
    optimal_expected_cost: float
    final_energy_mwh_by_storage: dict[str, float]
    steps: tuple[JointDPPathStep, ...]


@dataclass(frozen=True)
class _Action:
    charge_power_mw: float = 0.0
    discharge_power_mw: float = 0.0


class TwoAssetJointDPBenchmark:
    """Solve a finite-grid, finite-observation Bayesian DP exactly.

    The state is ``(period, energy_1, energy_2, scenario_belief)``. The
    benchmark enumerates every feasible joint storage action and uses the same
    one-bus operating costs as closed-loop simulation. Complexity grows with
    the Cartesian product of both energy grids, which is why this class is
    intentionally limited to two assets and short research cases.
    """

    tolerance = 1e-8

    def __init__(
        self,
        project: EnergyProject,
        *,
        state_grid_points: int = 9,
        probabilities: dict[str, float] | None = None,
    ):
        if len(project.storages) != 2:
            raise ValueError("the joint-DP benchmark requires exactly two storage assets")
        if not project.scenarios:
            raise ValueError("the joint-DP benchmark requires configured scenarios")
        if state_grid_points < 2:
            raise ValueError("state_grid_points must be at least two")
        self.project = project
        self.state_grid_points = state_grid_points
        self.storage = tuple(project.storages)
        self.scenarios = tuple(project.scenarios)
        probability_map = normalized_probabilities(project, probabilities)
        self.initial_belief = tuple(probability_map[item.id] for item in self.scenarios)
        self.grids = tuple(self._energy_grid(item) for item in self.storage)
        self.initial_state = tuple(
            self._energy_index(index, item.initial_energy_mwh)
            for index, item in enumerate(self.storage)
        )
        self._validate_inflow_alignment()

    @property
    def optimal_expected_cost(self) -> float:
        return self._value(0, self.initial_state[0], self.initial_state[1], self.initial_belief)

    def evaluate_path(self, realized_scenario_id: str) -> JointDPPathResult:
        scenario_index = next(
            (index for index, item in enumerate(self.scenarios) if item.id == realized_scenario_id),
            None,
        )
        if scenario_index is None:
            raise ValueError("realized_scenario_id does not match a configured scenario")

        state = self.initial_state
        belief = self.initial_belief
        total_cost = 0.0
        steps: list[JointDPPathStep] = []
        for period in range(self.project.number_of_periods):
            _, actions = self._decision(period, state[0], state[1], belief)
            transition = self._transition(period, state, actions, scenario_index)
            if transition is None:
                raise RuntimeError("the optimal joint-DP action became infeasible on its realized branch")
            next_state, period_cost = transition
            steps.append(JointDPPathStep(
                period=period,
                scenario_probabilities=self._belief_map(belief),
                energy_start_mwh_by_storage=self._state_map(state),
                energy_end_mwh_by_storage=self._state_map(next_state),
                actions=tuple(
                    JointStorageAction(storage.id, action.charge_power_mw, action.discharge_power_mw)
                    for storage, action in zip(self.storage, actions)
                ),
                period_cost=period_cost,
            ))
            total_cost += period_cost
            state = next_state
            belief = self._posterior(period, belief, scenario_index)

        terminal_cost = self._terminal_cost(state)
        if terminal_cost == inf:
            raise RuntimeError("the optimal joint-DP path violates a terminal energy minimum")
        total_cost += terminal_cost
        return JointDPPathResult(
            realized_scenario_id=realized_scenario_id,
            total_cost=total_cost,
            optimal_expected_cost=self.optimal_expected_cost,
            final_energy_mwh_by_storage=self._state_map(state),
            steps=tuple(steps),
        )

    @lru_cache(maxsize=None)
    def _value(self, period: int, state_0: int, state_1: int, belief: tuple[float, ...]) -> float:
        if period == self.project.number_of_periods:
            return self._terminal_cost((state_0, state_1))
        return self._decision(period, state_0, state_1, belief)[0]

    @lru_cache(maxsize=None)
    def _decision(
        self,
        period: int,
        state_0: int,
        state_1: int,
        belief: tuple[float, ...],
    ) -> tuple[float, tuple[_Action, _Action]]:
        state = (state_0, state_1)
        best_value = inf
        best_actions: tuple[_Action, _Action] | None = None
        for first in self._actions(0, state_0):
            for second in self._actions(1, state_1):
                actions = (first, second)
                value = 0.0
                feasible = True
                for scenario_index, probability in enumerate(belief):
                    if probability <= self.tolerance:
                        continue
                    transition = self._transition(period, state, actions, scenario_index)
                    if transition is None:
                        feasible = False
                        break
                    next_state, period_cost = transition
                    posterior = self._posterior(period, belief, scenario_index)
                    continuation = self._value(
                        period + 1, next_state[0], next_state[1], posterior
                    )
                    if continuation == inf:
                        feasible = False
                        break
                    value += probability * (period_cost + continuation)
                if feasible and value < best_value - self.tolerance:
                    best_value = value
                    best_actions = actions
        if best_actions is None:
            raise RuntimeError(f"joint-DP benchmark has no feasible action at period {period}")
        return best_value, best_actions

    def _actions(self, storage_index: int, state_index: int) -> tuple[_Action, ...]:
        storage = self.storage[storage_index]
        grid = self.grids[storage_index]
        energy = grid[state_index]
        hours = self.project.interval_hours
        actions = [_Action()]
        for target_index, target in enumerate(grid):
            if target_index == state_index:
                continue
            if target > energy:
                charge = (target - energy) / storage.charge_efficiency / hours
                if charge <= storage.maximum_charge_power_mw + self.tolerance:
                    actions.append(_Action(charge_power_mw=charge))
            else:
                discharge = (energy - target) * storage.discharge_efficiency / hours
                if discharge <= storage.maximum_discharge_power_mw + self.tolerance:
                    actions.append(_Action(discharge_power_mw=discharge))
        return tuple(actions)

    def _transition(
        self,
        period: int,
        state: tuple[int, int],
        actions: tuple[_Action, _Action],
        scenario_index: int,
    ) -> tuple[tuple[int, int], float] | None:
        scenario = self.scenarios[scenario_index]
        hours = self.project.interval_hours
        next_state: list[int] = []
        total_spill = 0.0
        storage_cost = 0.0
        for index, (storage, action) in enumerate(zip(self.storage, actions)):
            energy = self.grids[index][state[index]]
            inflow = self._inflow(scenario, index, period)
            after_action = (
                energy
                + storage.charge_efficiency * action.charge_power_mw * hours
                - action.discharge_power_mw * hours / storage.discharge_efficiency
            )
            unconstrained = after_action + inflow
            spill = max(0.0, unconstrained - storage.energy_capacity_mwh)
            if spill > inflow + self.tolerance:
                return None
            next_energy = unconstrained - spill
            if next_energy < storage.minimum_energy_mwh - self.tolerance:
                return None
            try:
                next_state.append(self._energy_index(index, next_energy))
            except ValueError:
                return None
            total_spill += spill
            storage_cost += hours * (
                action.charge_power_mw * storage.variable_charge_cost_per_mwh
                + action.discharge_power_mw * storage.variable_discharge_cost_per_mwh
            )

        demand = self.project.demand_mwh[period] * scenario.demand_multiplier[period]
        renewable = self.project.renewable_generation_mwh[period] * scenario.renewable_multiplier[period]
        import_price = self.project.grid_import_price_per_mwh[period] * scenario.price_multiplier[period]
        export_price = self.project.grid_export_price_per_mwh[period] * scenario.price_multiplier[period]
        import_availability = (
            scenario.grid_import_availability[period]
            if scenario.grid_import_availability
            else self.project.grid_import_availability[period]
        )
        export_availability = (
            scenario.grid_export_availability[period]
            if scenario.grid_export_availability
            else self.project.grid_export_availability[period]
        )
        total_charge = sum(action.charge_power_mw for action in actions) * hours
        total_discharge = sum(action.discharge_power_mw for action in actions) * hours
        net_grid_need = demand + total_charge - renewable - total_discharge
        import_limit = (
            inf
            if self.project.grid_import_capacity_mw is None
            else self.project.grid_import_capacity_mw * import_availability * hours
        )
        export_limit = (
            inf
            if self.project.grid_export_capacity_mw is None
            else self.project.grid_export_capacity_mw * export_availability * hours
        )
        grid_import = min(max(0.0, net_grid_need), import_limit)
        unserved = max(0.0, net_grid_need - grid_import)
        grid_export = min(max(0.0, -net_grid_need), export_limit)
        curtailment = min(renewable, max(0.0, -net_grid_need - grid_export))
        if -net_grid_need - grid_export - curtailment > self.tolerance:
            return None
        period_cost = (
            grid_import * import_price
            - grid_export * export_price
            + storage_cost
            + unserved * self.project.shortage_penalty_per_mwh
            + total_spill * self.project.spill_penalty_per_mwh
        )
        return (next_state[0], next_state[1]), period_cost

    def _posterior(
        self,
        period: int,
        belief: tuple[float, ...],
        observed_scenario_index: int,
    ) -> tuple[float, ...]:
        observed = self._observation_signature(self.scenarios[observed_scenario_index], period)
        retained = tuple(
            probability
            if self._observation_signature(scenario, period) == observed
            else 0.0
            for scenario, probability in zip(self.scenarios, belief)
        )
        total = sum(retained)
        if total <= self.tolerance:
            raise RuntimeError("joint-DP observation has zero probability under the current belief")
        return tuple(round(value / total, 12) for value in retained)

    def _observation_signature(self, scenario: EnergyScenario, period: int) -> tuple[float, ...]:
        values = [
            self.project.demand_mwh[period] * scenario.demand_multiplier[period],
            self.project.renewable_generation_mwh[period] * scenario.renewable_multiplier[period],
            self.project.grid_import_price_per_mwh[period] * scenario.price_multiplier[period],
            self.project.grid_export_price_per_mwh[period] * scenario.price_multiplier[period],
            scenario.grid_import_availability[period]
            if scenario.grid_import_availability
            else self.project.grid_import_availability[period],
            scenario.grid_export_availability[period]
            if scenario.grid_export_availability
            else self.project.grid_export_availability[period],
        ]
        values.extend(self._inflow(scenario, index, period) for index in range(2))
        return tuple(round(value, 12) for value in values)

    def _terminal_cost(self, state: tuple[int, int]) -> float:
        cost = 0.0
        for index, storage in enumerate(self.storage):
            energy = self.grids[index][state[index]]
            if energy < storage.terminal_energy_minimum_mwh - self.tolerance:
                return inf
            cost -= self.project.terminal_value_for_storage(storage) * energy
        return cost

    def _energy_grid(self, storage: StorageAsset) -> tuple[float, ...]:
        step = (storage.energy_capacity_mwh - storage.minimum_energy_mwh) / (self.state_grid_points - 1)
        return tuple(
            storage.minimum_energy_mwh + index * step
            for index in range(self.state_grid_points)
        )

    def _energy_index(self, storage_index: int, energy_mwh: float) -> int:
        grid = self.grids[storage_index]
        index = min(range(len(grid)), key=lambda candidate: abs(grid[candidate] - energy_mwh))
        if not isclose(grid[index], energy_mwh, abs_tol=self.tolerance):
            storage = self.storage[storage_index]
            raise ValueError(
                f"energy {energy_mwh} MWh for {storage.id} is not on the joint-DP state grid"
            )
        return index

    def _validate_inflow_alignment(self) -> None:
        for scenario in self.scenarios:
            for storage_index, storage in enumerate(self.storage):
                step = self.grids[storage_index][1] - self.grids[storage_index][0]
                for inflow in (
                    self._inflow(scenario, storage_index, period)
                    for period in range(self.project.number_of_periods)
                ):
                    multiple = inflow / step
                    if not isclose(multiple, round(multiple), abs_tol=self.tolerance):
                        raise ValueError(
                            f"inflow for {storage.id} must align with its joint-DP energy grid"
                        )

    def _inflow(self, scenario: EnergyScenario, storage_index: int, period: int) -> float:
        storage = self.storage[storage_index]
        values = scenario.natural_inflow_mwh_by_storage.get(
            storage.id,
            scenario.natural_inflow_mwh
            if storage_index == 0
            else [0.0] * self.project.number_of_periods,
        )
        return values[period]

    def _state_map(self, state: tuple[int, int]) -> dict[str, float]:
        return {
            storage.id: self.grids[index][state[index]]
            for index, storage in enumerate(self.storage)
        }

    def _belief_map(self, belief: tuple[float, ...]) -> dict[str, float]:
        return {scenario.id: belief[index] for index, scenario in enumerate(self.scenarios)}
