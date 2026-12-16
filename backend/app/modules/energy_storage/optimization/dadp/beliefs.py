"""Finite-scenario Bayesian belief updates.

The update mirrors the thesis formulation: scenarios are persistent hypotheses,
and observations change their posterior probabilities without expanding the
physical state of each asset-level dynamic program.
"""

from __future__ import annotations

from math import exp, log

from ...schemas import EnergyProject


def normalized_probabilities(project: EnergyProject, supplied: dict[str, float] | None = None) -> dict[str, float]:
    """Return validated probabilities for every configured scenario."""
    if not project.scenarios:
        raise ValueError("the Bayesian DADP policy requires at least one configured energy scenario")
    if supplied is not None:
        unknown = set(supplied) - {scenario.id for scenario in project.scenarios}
        missing = {scenario.id for scenario in project.scenarios} - set(supplied)
        if unknown or missing:
            raise ValueError(f"scenario probabilities must match configured scenarios; missing={sorted(missing)}, unknown={sorted(unknown)}")
        weights = {scenario.id: float(supplied[scenario.id]) for scenario in project.scenarios}
    else:
        explicit = [scenario.probability for scenario in project.scenarios]
        weights = (
            {scenario.id: float(scenario.probability) for scenario in project.scenarios}
            if all(value is not None for value in explicit) and sum(float(value) for value in explicit) > 0
            else {scenario.id: 1.0 for scenario in project.scenarios}
        )
    if any(value < 0 for value in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("scenario probabilities must be nonnegative and have a positive sum")
    total = sum(weights.values())
    return {scenario_id: value / total for scenario_id, value in weights.items()}


def update_probabilities(
    project: EnergyProject,
    prior: dict[str, float],
    period: int,
    *,
    observed_demand_mwh: float,
    observed_renewable_mwh: float,
    observed_import_price_per_mwh: float,
    observed_inflow_mwh_by_storage: dict[str, float] | None = None,
    observation_std_fraction: float = 0.10,
) -> dict[str, float]:
    """Apply a numerically stable Gaussian-likelihood Bayesian update.

    Demand, renewable output, and import price are treated as conditionally
    independent observations around each scenario trajectory. Their standard
    deviation is a fraction of the common base forecast, matching the
    measurement-noise model used by closed-loop validation. A scale floor
    prevents deterministic zero forecasts from creating singular likelihoods.
    """
    prior = normalized_probabilities(project, prior)
    observations = (
        (observed_demand_mwh, project.demand_mwh[period], "demand_multiplier"),
        (observed_renewable_mwh, project.renewable_generation_mwh[period], "renewable_multiplier"),
        (observed_import_price_per_mwh, project.grid_import_price_per_mwh[period], "price_multiplier"),
    )
    log_weights: dict[str, float] = {}
    for scenario in project.scenarios:
        score = log(max(prior[scenario.id], 1e-300))
        for observed, base, multiplier_field in observations:
            if abs(base) <= 1e-12:
                continue
            expected = base * getattr(scenario, multiplier_field)[period]
            sigma = max(
                max(abs(base), 1.0) * observation_std_fraction,
                abs(base) * 1e-6,
                1e-6,
            )
            residual = (observed - expected) / sigma
            score += -0.5 * residual * residual - log(sigma)
        for index, storage in enumerate(project.storages):
            if observed_inflow_mwh_by_storage is None or storage.id not in observed_inflow_mwh_by_storage:
                continue
            inflows = scenario.natural_inflow_mwh_by_storage.get(
                storage.id,
                scenario.natural_inflow_mwh if index == 0 else [0.0] * project.number_of_periods,
            )
            observed = observed_inflow_mwh_by_storage[storage.id]
            expected = inflows[period]
            sigma = max(abs(expected) * observation_std_fraction, observation_std_fraction, 1e-6)
            residual = (observed - expected) / sigma
            score += -0.5 * residual * residual - log(sigma)
        log_weights[scenario.id] = score
    anchor = max(log_weights.values())
    weights = {scenario_id: exp(value - anchor) for scenario_id, value in log_weights.items()}
    total = sum(weights.values())
    return {scenario_id: value / total for scenario_id, value in weights.items()}
