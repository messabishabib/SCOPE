"""Portfolio recourse cuts for shared future scarcity.

The separable asset DPs do not retain the common grid limit in their state.
This module solves a small continuous relaxation of the remaining portfolio
problem and uses its initial-state duals to construct supporting hyperplanes.
The cuts are scenario- and stage-specific. Their maximum forms a coupled lower
approximation that replaces the separable continuation expression online.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from pyomo.environ import SolverFactory, Suffix, TransformationFactory, value
from pyomo.opt import TerminationCondition

from ...schemas import EnergyProject, EnergyScenario
from ..stochastic.model import build_model


@dataclass(frozen=True)
class PortfolioValueCut:
    intercept_eur: float
    coefficient_eur_per_mwh_by_storage: dict[str, float]
    reference_energy_mwh_by_storage: dict[str, float]
    alignment_offset_eur: float = 0.0

    def as_model_data(self) -> dict[str, object]:
        return {
            "intercept_eur": self.intercept_eur,
            "coefficient_eur_per_mwh_by_storage": dict(
                self.coefficient_eur_per_mwh_by_storage
            ),
        }


def train_portfolio_cuts(
    project: EnergyProject,
    scenario: EnergyScenario,
    target_energy_by_stage: dict[str, list[float]],
    base_anchor_cost_by_stage: dict[int, float],
    stages: Iterable[int] | None = None,
    *,
    reuse_recourse: bool = False,
) -> dict[int, tuple[PortfolioValueCut, ...]]:
    """Build a small set of LP recourse cuts for each nonterminal stage.

    The relaxed portfolio value and the separable value differ by a
    state-independent constant.  Aligning them at the full-energy state keeps
    the existing DADP scale while retaining the LP's coupled marginal values.
    """
    cuts_by_stage: dict[int, tuple[PortfolioValueCut, ...]] = {}
    selected_stages = (
        tuple(stages)
        if stages is not None
        else tuple(range(1, project.number_of_periods))
    )
    for stage in selected_stages:
        if not 1 <= stage < project.number_of_periods:
            continue
        anchor = {
            storage.id: storage.energy_capacity_mwh for storage in project.storages
        }
        recourse = (
            _RelaxedRecourseSolver(project, scenario, stage, anchor)
            if reuse_recourse else None
        )
        anchor_value, _ = (
            recourse.solve(anchor) if recourse is not None
            else _solve_relaxed_recourse(project, scenario, stage, anchor)
        )
        offset = base_anchor_cost_by_stage[stage] - anchor_value
        target = {
            storage.id: target_energy_by_stage[storage.id][stage]
            for storage in project.storages
        }
        # A low-energy interior probe exposes the scarcity slope without the
        # non-unique boundary duals that can occur exactly at minimum energy.
        probe = {
            storage.id: max(
                storage.minimum_energy_mwh
                + 0.01 * (storage.energy_capacity_mwh - storage.minimum_energy_mwh),
                storage.minimum_energy_mwh
                + 0.5 * (target[storage.id] - storage.minimum_energy_mwh),
            )
            for storage in project.storages
        }
        minimum = {
            storage.id: storage.minimum_energy_mwh
            for storage in project.storages
        }
        axis_targets = tuple(
            {
                **minimum,
                storage.id: target[storage.id],
            }
            for storage in project.storages
        )
        axis_probes = tuple(
            {
                **minimum,
                storage.id: max(
                    storage.minimum_energy_mwh
                    + 0.01
                    * (
                        storage.energy_capacity_mwh
                        - storage.minimum_energy_mwh
                    ),
                    storage.minimum_energy_mwh
                    + fraction
                    * (target[storage.id] - storage.minimum_energy_mwh),
                ),
            }
            for storage in project.storages
            for fraction in (0.5, 2 / 3, 0.8)
        )
        target_capacity_edges = tuple(
            {
                **target,
                storage.id: storage.energy_capacity_mwh,
            }
            for storage in project.storages
        )
        references = _unique_states(
            (
                probe,
                target,
                *axis_probes,
                *axis_targets,
                *target_capacity_edges,
                anchor,
            )
        )
        cuts_by_stage[stage] = train_portfolio_reference_cuts(
            project, scenario, stage, references, offset,
            _recourse=recourse, _reuse=reuse_recourse,
        )
    return cuts_by_stage


def train_portfolio_reference_cuts(
    project: EnergyProject,
    scenario: EnergyScenario,
    stage: int,
    references: Iterable[dict[str, float]],
    alignment_offset_eur: float,
    *,
    _recourse: _RelaxedRecourseSolver | None = None,
    _reuse: bool = True,
) -> tuple[PortfolioValueCut, ...]:
    """Build aligned cuts at explicit states without regenerating the base set."""
    cuts = []
    unique_references = _unique_states(tuple(references))
    if not unique_references:
        return ()
    recourse = _recourse
    if _reuse and recourse is None:
        recourse = _RelaxedRecourseSolver(
            project, scenario, stage, unique_references[0]
        )
    for reference in unique_references:
        recourse_value, coefficients = (
            recourse.solve(reference) if recourse is not None
            else _solve_relaxed_recourse(project, scenario, stage, reference)
        )
        intercept = recourse_value + alignment_offset_eur - sum(
            coefficients[storage_id] * energy
            for storage_id, energy in reference.items()
        )
        cuts.append(PortfolioValueCut(
            intercept_eur=float(intercept),
            coefficient_eur_per_mwh_by_storage=coefficients,
            reference_energy_mwh_by_storage=dict(reference),
            alignment_offset_eur=float(alignment_offset_eur),
        ))
    return tuple(cuts)


def _solve_relaxed_recourse(
    project: EnergyProject,
    scenario: EnergyScenario,
    stage: int,
    initial_energy_mwh_by_storage: dict[str, float],
) -> tuple[float, dict[str, float]]:
    return _RelaxedRecourseSolver(
        project, scenario, stage, initial_energy_mwh_by_storage
    ).solve(initial_energy_mwh_by_storage)


class _RelaxedRecourseSolver:
    """Reuse a stage's LP and solver while changing its initial-energy bounds."""

    def __init__(self, project, scenario, stage, initial_energy_mwh_by_storage):
        window = _remaining_project(
            project, scenario, stage, initial_energy_mwh_by_storage
        )
        self.model, _, _ = build_model(window, commitment_periods=1)
        self.model.dual = Suffix(direction=Suffix.IMPORT)
        TransformationFactory("core.relax_integer_vars").apply_to(self.model)
        self.optimizer = SolverFactory("appsi_highs")
        if not self.optimizer.available(exception_flag=False):
            raise RuntimeError(
                "HiGHS is unavailable. Install highspy from backend requirements."
            )
        self.scenario_id = scenario.id
        self.storage_ids = tuple(storage.id for storage in project.storages)

    def solve(self, initial_energy_mwh_by_storage):
        model = self.model
        for storage_id in self.storage_ids:
            model.initial_storage[self.scenario_id, storage_id].set_value(
                model.stored_energy_mwh[self.scenario_id, storage_id, 0]
                == initial_energy_mwh_by_storage[storage_id]
            )
        outcome = self.optimizer.solve(model)
        if outcome.solver.termination_condition != TerminationCondition.optimal:
            raise RuntimeError(
                "portfolio scarcity-cut relaxation did not solve to optimality"
            )
        coefficients = {
            storage_id: float(model.dual[model.initial_storage[self.scenario_id, storage_id]])
            for storage_id in self.storage_ids
        }
        return float(value(model.minimize_expected_total_system_cost)), coefficients


def _remaining_project(
    project: EnergyProject,
    scenario: EnergyScenario,
    stage: int,
    initial_energy_mwh_by_storage: dict[str, float],
) -> EnergyProject:
    payload = project.model_dump(mode="json")
    payload["number_of_periods"] = project.number_of_periods - stage
    for field in (
        "demand_mwh",
        "renewable_generation_mwh",
        "grid_import_price_per_mwh",
        "grid_export_price_per_mwh",
        "grid_import_availability",
        "grid_export_availability",
    ):
        payload[field] = payload[field][stage:]
    for storage_payload, storage in zip(payload["storages"], project.storages):
        storage_payload["initial_energy_mwh"] = initial_energy_mwh_by_storage[
            storage.id
        ]
    scenario_payload = scenario.model_dump(mode="json")
    scenario_payload.update({
        "probability": 1.0,
        "demand_multiplier": scenario_payload["demand_multiplier"][stage:],
        "renewable_multiplier": scenario_payload["renewable_multiplier"][stage:],
        "price_multiplier": scenario_payload["price_multiplier"][stage:],
        "grid_import_availability": scenario_payload[
            "grid_import_availability"
        ][stage:],
        "grid_export_availability": scenario_payload[
            "grid_export_availability"
        ][stage:],
        "natural_inflow_mwh": scenario_payload["natural_inflow_mwh"][stage:],
        "natural_inflow_mwh_by_storage": {
            storage_id: values[stage:]
            for storage_id, values in scenario_payload[
                "natural_inflow_mwh_by_storage"
            ].items()
        },
    })
    payload["scenarios"] = [scenario_payload]
    return EnergyProject.model_validate(payload)


def _unique_states(
    states: tuple[dict[str, float], ...],
) -> tuple[dict[str, float], ...]:
    unique: list[dict[str, float]] = []
    keys: set[tuple[tuple[str, float], ...]] = set()
    for state in states:
        key = tuple(sorted(
            (storage_id, round(energy, 10))
            for storage_id, energy in state.items()
        ))
        if key not in keys:
            keys.add(key)
            unique.append(state)
    return tuple(unique)
