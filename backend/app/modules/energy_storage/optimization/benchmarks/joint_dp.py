"""Centralized dynamic-programming benchmarks for small asset portfolios.

This module is deliberately research-only. It retains the full joint energy
state and therefore provides a small centralized reference against which the
separable Bayesian-DADP value approximation can be measured.

Scenario trajectories are persistent hypotheses. Exogenous quantities are
observed after each action. The deterministic-observation benchmark conditions
on exact observation partitions. The matched-information benchmark integrates
Gaussian observations by quadrature and calls the same Bayesian update as
DADP. Energy and actions are exact on the configured finite grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import inf, isclose

from ...schemas import EnergyProject, EnergyScenario, StorageAsset
from ..dadp.beliefs import normalized_probabilities, update_probabilities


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
    actions: tuple[JointStorageAction, ...]
    period_cost: float


@dataclass(frozen=True)
class JointDPPathResult:
    realized_scenario_id: str
    total_cost: float
    optimal_expected_cost: float
    final_energy_mwh_by_storage: dict[str, float]
    steps: tuple[JointDPPathStep, ...]


@dataclass(frozen=True)
class JointDPObservation:
    """One observation vector supplied to both centralized DP and DADP."""

    demand_mwh: float
    renewable_mwh: float
    import_price_per_mwh: float
    inflow_mwh_by_storage: tuple[tuple[str, float], ...] = ()

    @property
    def inflow_map(self) -> dict[str, float]:
        return dict(self.inflow_mwh_by_storage)


@dataclass(frozen=True)
class _Action:
    charge_power_mw: float = 0.0
    discharge_power_mw: float = 0.0


class MultiAssetJointDPBenchmark:
    """Solve a finite-grid, finite-observation Bayesian DP exactly.

    The state is ``(period, energy_1, ..., energy_n, scenario_belief)``. The
    benchmark enumerates every feasible joint storage action and uses the same
    one-bus operating costs as closed-loop simulation. Complexity grows with
    the Cartesian product of all energy and action grids, which is why this
    class is intended only for tiny research cases.
    """

    tolerance = 1e-8

    def __init__(
        self,
        project: EnergyProject,
        *,
        state_grid_points: int = 9,
        probabilities: dict[str, float] | None = None,
    ):
        if not project.storages:
            raise ValueError("the joint-DP benchmark requires at least one storage asset")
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
        return self._value(0, self.initial_state, self.initial_belief)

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
            _, actions = self._decision(period, state, belief)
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
    def _value(
        self,
        period: int,
        state: tuple[int, ...],
        belief: tuple[float, ...],
    ) -> float:
        if period == self.project.number_of_periods:
            return self._terminal_cost(state)
        return self._decision(period, state, belief)[0]

    @lru_cache(maxsize=None)
    def _decision(
        self,
        period: int,
        state: tuple[int, ...],
        belief: tuple[float, ...],
    ) -> tuple[float, tuple[_Action, ...]]:
        best_value = inf
        best_actions: tuple[_Action, ...] | None = None
        action_sets = (
            self._actions(storage_index, state_index)
            for storage_index, state_index in enumerate(state)
        )
        for actions in product(*action_sets):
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
                continuation = self._value(period + 1, next_state, posterior)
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
        state: tuple[int, ...],
        actions: tuple[_Action, ...],
        scenario_index: int,
    ) -> tuple[tuple[int, ...], float] | None:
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
        return tuple(next_state), period_cost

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
        values.extend(
            self._inflow(scenario, index, period)
            for index in range(len(self.storage))
        )
        return tuple(round(value, 12) for value in values)

    def _terminal_cost(self, state: tuple[int, ...]) -> float:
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

    def _state_map(self, state: tuple[int, ...]) -> dict[str, float]:
        return {
            storage.id: self.grids[index][state[index]]
            for index, storage in enumerate(self.storage)
        }

    def _belief_map(self, belief: tuple[float, ...]) -> dict[str, float]:
        return {scenario.id: belief[index] for index, scenario in enumerate(self.scenarios)}


class TwoAssetJointDPBenchmark(MultiAssetJointDPBenchmark):
    """Backward-compatible exact benchmark restricted to two storage assets."""

    def __init__(self, project: EnergyProject, **kwargs):
        if len(project.storages) != 2:
            raise ValueError("the joint-DP benchmark requires exactly two storage assets")
        super().__init__(project, **kwargs)


class NoisyTwoAssetJointDPBenchmark(TwoAssetJointDPBenchmark):
    """Centralized finite-grid DP with Gaussian-observation quadrature.

    The physical state and joint storage action grid are identical to
    :class:`TwoAssetJointDPBenchmark`. Unlike the deterministic-observation
    benchmark, continuation values integrate over noisy observations and use
    the production Bayesian update. This gives the centralized controller the
    same information model as Bayesian DADP.

    The quadrature is deliberately limited to the small research benchmark.
    Only observations whose scenario means differ are integrated because
    scenario-invariant likelihood factors cancel from Bayes' rule.
    """

    _STANDARD_NORMAL_QUADRATURE = {
        1: ((0.0, 1.0),),
        3: (
            (-1.7320508075688772, 1.0 / 6.0),
            (0.0, 2.0 / 3.0),
            (1.7320508075688772, 1.0 / 6.0),
        ),
        5: (
            (-2.8569700138728056, 0.0112574113277207),
            (-1.355626179974266, 0.2220759220056126),
            (0.0, 0.5333333333333333),
            (1.355626179974266, 0.2220759220056126),
            (2.8569700138728056, 0.0112574113277207),
        ),
    }

    def __init__(
        self,
        project: EnergyProject,
        *,
        state_grid_points: int = 9,
        probabilities: dict[str, float] | None = None,
        observation_noise_std_fraction: float = 0.10,
        belief_std_fraction: float | None = None,
        quadrature_points: int = 5,
    ):
        if observation_noise_std_fraction < 0:
            raise ValueError("observation_noise_std_fraction must be nonnegative")
        if belief_std_fraction is not None and belief_std_fraction <= 0:
            raise ValueError("belief_std_fraction must be positive")
        if quadrature_points not in self._STANDARD_NORMAL_QUADRATURE:
            raise ValueError("quadrature_points must be one of 1, 3, or 5")
        self.observation_noise_std_fraction = observation_noise_std_fraction
        self.belief_std_fraction = (
            max(observation_noise_std_fraction, 1e-3)
            if belief_std_fraction is None
            else belief_std_fraction
        )
        self.quadrature_points = quadrature_points
        super().__init__(
            project,
            state_grid_points=state_grid_points,
            probabilities=probabilities,
        )

    def evaluate_path(
        self,
        realized_scenario_id: str,
        observations: tuple[JointDPObservation, ...],
    ) -> JointDPPathResult:
        """Evaluate the centralized policy on a supplied noisy observation path."""
        scenario_index = next(
            (index for index, item in enumerate(self.scenarios) if item.id == realized_scenario_id),
            None,
        )
        if scenario_index is None:
            raise ValueError("realized_scenario_id does not match a configured scenario")
        if len(observations) != self.project.number_of_periods:
            raise ValueError("one observation vector is required for every project period")

        state = self.initial_state
        belief = self.initial_belief
        total_cost = 0.0
        steps: list[JointDPPathStep] = []
        for period, observation in enumerate(observations):
            _, actions = self._decision(period, state, belief)
            transition = self._transition(period, state, actions, scenario_index)
            if transition is None:
                raise RuntimeError("the optimal noisy joint-DP action became infeasible on its realized branch")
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
            belief = self._posterior_from_observation(period, belief, observation)

        terminal_cost = self._terminal_cost(state)
        if terminal_cost == inf:
            raise RuntimeError("the optimal noisy joint-DP path violates a terminal energy minimum")
        total_cost += terminal_cost
        return JointDPPathResult(
            realized_scenario_id=realized_scenario_id,
            total_cost=total_cost,
            optimal_expected_cost=self.optimal_expected_cost,
            final_energy_mwh_by_storage=self._state_map(state),
            steps=tuple(steps),
        )

    @lru_cache(maxsize=None)
    def _decision(
        self,
        period: int,
        state: tuple[int, ...],
        belief: tuple[float, ...],
    ) -> tuple[float, tuple[_Action, ...]]:
        best_value = inf
        best_actions: tuple[_Action, ...] | None = None
        action_sets = (
            self._actions(storage_index, state_index)
            for storage_index, state_index in enumerate(state)
        )
        for actions in product(*action_sets):
            value = 0.0
            feasible = True
            for scenario_index, scenario_probability in enumerate(belief):
                if scenario_probability <= self.tolerance:
                    continue
                transition = self._transition(period, state, actions, scenario_index)
                if transition is None:
                    feasible = False
                    break
                next_state, period_cost = transition
                continuation = 0.0
                if period + 1 == self.project.number_of_periods:
                    continuation = self._terminal_cost(next_state)
                else:
                    for observation_probability, observation in self._observation_quadrature(
                        period, scenario_index
                    ):
                        posterior = self._posterior_from_observation(
                            period, belief, observation
                        )
                        future = self._value(period + 1, next_state, posterior)
                        if future == inf:
                            feasible = False
                            break
                        continuation += observation_probability * future
                if not feasible or continuation == inf:
                    feasible = False
                    break
                value += scenario_probability * (period_cost + continuation)
            if feasible and value < best_value - self.tolerance:
                best_value = value
                best_actions = actions
        if best_actions is None:
            raise RuntimeError(f"noisy joint-DP benchmark has no feasible action at period {period}")
        return best_value, best_actions

    @lru_cache(maxsize=None)
    def _observation_quadrature(
        self,
        period: int,
        scenario_index: int,
    ) -> tuple[tuple[float, JointDPObservation], ...]:
        scenario = self.scenarios[scenario_index]
        demand = self.project.demand_mwh[period] * scenario.demand_multiplier[period]
        renewable = (
            self.project.renewable_generation_mwh[period]
            * scenario.renewable_multiplier[period]
        )
        import_price = (
            self.project.grid_import_price_per_mwh[period]
            * scenario.price_multiplier[period]
        )
        inflows = tuple(
            (storage.id, self._inflow(scenario, index, period))
            for index, storage in enumerate(self.storage)
        )
        template = JointDPObservation(demand, renewable, import_price, inflows)
        channels = self._informative_channels(period)
        if self.observation_noise_std_fraction <= 0 or not channels:
            return ((1.0, template),)

        branches: dict[JointDPObservation, float] = {}
        quadrature = self._STANDARD_NORMAL_QUADRATURE[self.quadrature_points]
        for nodes in product(quadrature, repeat=len(channels)):
            probability = 1.0
            values = {
                "demand": demand,
                "renewable": renewable,
                "import_price": import_price,
                **{f"inflow:{storage_id}": value for storage_id, value in inflows},
            }
            for channel, (standard_normal, weight) in zip(channels, nodes):
                probability *= weight
                mean = values[channel]
                base = self._observation_scale_base(channel, period, mean)
                sigma = self.observation_noise_std_fraction * max(abs(base), 1.0)
                values[channel] = max(0.0, mean + sigma * standard_normal)
            observation = JointDPObservation(
                values["demand"],
                values["renewable"],
                values["import_price"],
                tuple(
                    (storage.id, values[f"inflow:{storage.id}"])
                    for storage in self.storage
                ),
            )
            branches[observation] = branches.get(observation, 0.0) + probability
        return tuple((probability, observation) for observation, probability in branches.items())

    @lru_cache(maxsize=None)
    def _informative_channels(self, period: int) -> tuple[str, ...]:
        channels: list[str] = []
        bases_and_means = (
            (
                "demand",
                self.project.demand_mwh[period],
                tuple(
                    self.project.demand_mwh[period] * scenario.demand_multiplier[period]
                    for scenario in self.scenarios
                ),
            ),
            (
                "renewable",
                self.project.renewable_generation_mwh[period],
                tuple(
                    self.project.renewable_generation_mwh[period]
                    * scenario.renewable_multiplier[period]
                    for scenario in self.scenarios
                ),
            ),
            (
                "import_price",
                self.project.grid_import_price_per_mwh[period],
                tuple(
                    self.project.grid_import_price_per_mwh[period]
                    * scenario.price_multiplier[period]
                    for scenario in self.scenarios
                ),
            ),
        )
        for name, base, means in bases_and_means:
            if abs(base) > 1e-12 and max(means) - min(means) > self.tolerance:
                channels.append(name)
        for index, storage in enumerate(self.storage):
            means = tuple(self._inflow(scenario, index, period) for scenario in self.scenarios)
            if max(means) - min(means) > self.tolerance:
                channels.append(f"inflow:{storage.id}")
        if len(channels) > 3:
            raise ValueError(
                "the noisy joint-DP benchmark supports at most three informative "
                "observation channels per period"
            )
        return tuple(channels)

    def _observation_scale_base(self, channel: str, period: int, mean: float) -> float:
        if channel == "demand":
            return self.project.demand_mwh[period]
        if channel == "renewable":
            return self.project.renewable_generation_mwh[period]
        if channel == "import_price":
            return self.project.grid_import_price_per_mwh[period]
        return mean

    def _posterior_from_observation(
        self,
        period: int,
        belief: tuple[float, ...],
        observation: JointDPObservation,
    ) -> tuple[float, ...]:
        posterior = update_probabilities(
            self.project,
            self._belief_map(belief),
            period,
            observed_demand_mwh=observation.demand_mwh,
            observed_renewable_mwh=observation.renewable_mwh,
            observed_import_price_per_mwh=observation.import_price_per_mwh,
            observed_inflow_mwh_by_storage=observation.inflow_map,
            observation_std_fraction=self.belief_std_fraction,
        )
        return tuple(round(posterior[scenario.id], 12) for scenario in self.scenarios)
