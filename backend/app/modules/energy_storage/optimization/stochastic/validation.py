from pyomo.environ import value

from .constraints import demand, export_availability, import_availability, natural_inflow, renewable


def validate_solution(model, data, scenarios, commitment_periods: int, tolerance: float = 1e-5):
    balance, transitions, simultaneous, nonanticipativity, spill_limits = [], [], [], [], []
    import_limit_violations, export_limit_violations = [], []
    import_limits, export_limits, import_values, export_values = [], [], [], []
    storages = {storage.id: storage for storage in data.storages}
    first_storage_id, hours = data.storages[0].id, data.interval_hours
    scenario_ids, reference = list(scenarios), list(scenarios)[0]
    for sid, scenario in scenarios.items():
        for t in range(data.number_of_periods):
            total_charge = sum(value(model.charge_power_mw[sid, a, t]) for a in model.STORAGES)
            total_discharge = sum(value(model.discharge_power_mw[sid, a, t]) for a in model.STORAGES)
            supply = renewable(data, scenario, t) - value(model.renewable_curtailment_mwh[sid, t]) + value(model.grid_import_mwh[sid, t]) + total_discharge * hours + value(model.unserved_energy_mwh[sid, t])
            use = demand(data, scenario, t) + total_charge * hours + value(model.grid_export_mwh[sid, t])
            balance.append(abs(supply - use))
            if data.grid_import_capacity_mw is not None:
                actual, limit = value(model.grid_import_mwh[sid, t]), data.grid_import_capacity_mw * import_availability(data, scenario, t) * hours
                import_values.append(actual)
                import_limits.append(limit)
                import_limit_violations.append(max(0.0, actual - limit))
            if data.grid_export_capacity_mw is not None:
                actual, limit = value(model.grid_export_mwh[sid, t]), data.grid_export_capacity_mw * export_availability(data, scenario, t) * hours
                export_values.append(actual)
                export_limits.append(limit)
                export_limit_violations.append(max(0.0, actual - limit))
            for a in model.STORAGES:
                storage = storages[a]
                charge, discharge = value(model.charge_power_mw[sid, a, t]), value(model.discharge_power_mw[sid, a, t])
                inflow = natural_inflow(scenario, a, t, first_storage_id)
                spill = value(model.spilled_inflow_mwh[sid, a, t])
                expected = value(model.stored_energy_mwh[sid, a, t]) + storage.charge_efficiency * charge * hours - discharge * hours / storage.discharge_efficiency + inflow - spill
                transitions.append(abs(value(model.stored_energy_mwh[sid, a, t + 1]) - expected))
                spill_limits.append(max(0.0, spill - inflow))
                simultaneous.append(min(charge, discharge))
                if sid != reference and t < min(commitment_periods, data.number_of_periods):
                    nonanticipativity.extend([abs(charge-value(model.charge_power_mw[reference, a, t])), abs(discharge-value(model.discharge_power_mw[reference, a, t]))])
    maximum = max(balance + transitions + simultaneous + nonanticipativity + spill_limits + import_limit_violations + export_limit_violations, default=0)
    import_utilization = [actual / limit for actual, limit in zip(import_values, import_limits) if limit > tolerance]
    export_utilization = [actual / limit for actual, limit in zip(export_values, export_limits) if limit > tolerance]
    return {
        "solution_validated": maximum <= tolerance,
        "maximum_energy_balance_residual_mwh": max(balance, default=0),
        "maximum_storage_transition_residual_mwh": max(transitions, default=0),
        "maximum_simultaneous_charge_discharge_mw": max(simultaneous, default=0),
        "maximum_nonanticipativity_residual": max(nonanticipativity, default=0),
        "maximum_spill_limit_violation_mwh": max(spill_limits, default=0),
        "maximum_grid_import_limit_violation_mwh": max(import_limit_violations, default=0),
        "maximum_grid_export_limit_violation_mwh": max(export_limit_violations, default=0),
        "grid_import_binding_scenario_periods": sum(abs(actual - limit) <= tolerance for actual, limit in zip(import_values, import_limits)),
        "grid_export_binding_scenario_periods": sum(abs(actual - limit) <= tolerance for actual, limit in zip(export_values, export_limits)),
        "grid_import_outage_scenario_periods": sum(limit <= tolerance for limit in import_limits),
        "grid_export_outage_scenario_periods": sum(limit <= tolerance for limit in export_limits),
        "maximum_grid_import_utilization": max(import_utilization, default=None),
        "maximum_grid_export_utilization": max(export_utilization, default=None),
        "shared_commitment_periods": min(commitment_periods, data.number_of_periods),
        "storage_count": len(data.storages),
    }
