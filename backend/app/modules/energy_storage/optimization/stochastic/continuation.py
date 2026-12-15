"""Optional piecewise continuation values for a stochastic dispatch model."""

from pyomo.environ import (
    Binary,
    ConstraintList,
    Expression,
    NonNegativeReals,
    Reals,
    Set,
    Var,
)


def add_piecewise_continuation(model, curves_by_scenario) -> None:
    """Embed each scenario/asset value curve with adjacent convex weights.

    The binary segment selector provides the SOS2 adjacency condition without
    relying on solver-specific SOS support.  This path is used by Bayesian
    DADP; ordinary stochastic planning keeps its linear terminal-value model.
    """
    point_indices = []
    segment_indices = []
    for scenario_id in model.SCENARIOS:
        for storage_id in model.STORAGES:
            curve = curves_by_scenario[scenario_id][storage_id]
            grid = curve["energy_grid_mwh"]
            costs = curve["cost"]
            if len(grid) < 2 or len(grid) != len(costs):
                raise ValueError("continuation curves require matching grids and at least two points")
            point_indices.extend(
                (scenario_id, storage_id, index) for index in range(len(grid))
            )
            segment_indices.extend(
                (scenario_id, storage_id, index) for index in range(len(grid) - 1)
            )

    model.CONTINUATION_POINTS = Set(dimen=3, initialize=point_indices)
    model.CONTINUATION_SEGMENTS = Set(dimen=3, initialize=segment_indices)
    model.continuation_weight = Var(
        model.CONTINUATION_POINTS, domain=NonNegativeReals
    )
    model.continuation_segment = Var(
        model.CONTINUATION_SEGMENTS, domain=Binary
    )
    model.continuation_interpolation = ConstraintList()

    terminal_period = max(model.STATE_PERIODS)
    for scenario_id in model.SCENARIOS:
        for storage_id in model.STORAGES:
            grid = curves_by_scenario[scenario_id][storage_id]["energy_grid_mwh"]
            last_point = len(grid) - 1
            model.continuation_interpolation.add(
                sum(
                    model.continuation_weight[scenario_id, storage_id, index]
                    for index in range(len(grid))
                )
                == 1
            )
            model.continuation_interpolation.add(
                model.stored_energy_mwh[scenario_id, storage_id, terminal_period]
                == sum(
                    grid[index]
                    * model.continuation_weight[scenario_id, storage_id, index]
                    for index in range(len(grid))
                )
            )
            model.continuation_interpolation.add(
                sum(
                    model.continuation_segment[scenario_id, storage_id, index]
                    for index in range(last_point)
                )
                == 1
            )
            for index in range(len(grid)):
                adjacent = []
                if index > 0:
                    adjacent.append(
                        model.continuation_segment[scenario_id, storage_id, index - 1]
                    )
                if index < last_point:
                    adjacent.append(
                        model.continuation_segment[scenario_id, storage_id, index]
                    )
                model.continuation_interpolation.add(
                    model.continuation_weight[scenario_id, storage_id, index]
                    <= sum(adjacent)
                )

    model.continuation_cost = Expression(
        model.SCENARIOS,
        rule=lambda m, s: sum(
            curves_by_scenario[s][a]["cost"][index]
            * m.continuation_weight[s, a, index]
            for a in m.STORAGES
            for index in range(len(curves_by_scenario[s][a]["energy_grid_mwh"]))
        ),
    )


def add_portfolio_continuation(model, cuts_by_scenario) -> None:
    """Form an SDDP-style lower envelope from portfolio LP cuts.

    When cuts are available they replace the separable terminal expression in
    the online objective.  Taking a maximum with that expression is invalid:
    the separable approximation is not a supporting cut of the coupled value
    function and can dominate precisely where shared scarcity matters.
    """
    model.portfolio_continuation_cost = Var(model.SCENARIOS, domain=Reals)
    model.portfolio_continuation_cuts = ConstraintList()
    for scenario_id in model.SCENARIOS:
        cuts = cuts_by_scenario.get(scenario_id, ())
        if not cuts:
            raise ValueError(
                f"portfolio continuation requires a cut for scenario {scenario_id}"
            )
        for cut in cuts:
            coefficients = cut["coefficient_eur_per_mwh_by_storage"]
            model.portfolio_continuation_cuts.add(
                model.portfolio_continuation_cost[scenario_id]
                >= cut["intercept_eur"]
                + sum(
                    coefficients[storage_id]
                    * model.stored_energy_mwh[
                        scenario_id, storage_id, max(model.STATE_PERIODS)
                    ]
                    for storage_id in model.STORAGES
                )
            )
