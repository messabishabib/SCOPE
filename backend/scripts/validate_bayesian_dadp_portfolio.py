"""Run research-only Bayesian-DADP portfolio scaling checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.modules.energy_storage.optimization.benchmarks.portfolio_scaling import (  # noqa: E402
    PortfolioScalingSettings,
    generate_portfolio_scaling_cases,
    run_portfolio_scaling,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check Bayesian DADP scaling on heterogeneous storage portfolios."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--asset-counts", type=int, nargs="+", default=[3, 5, 10])
    parser.add_argument("--horizon-periods", type=int, default=6)
    parser.add_argument("--state-grid-points", type=int, default=17)
    parser.add_argument("--action-grid-points", type=int, default=9)
    parser.add_argument("--coordination-iterations", type=int, default=80)
    parser.add_argument("--time-limit-seconds", type=int, default=30)
    parser.add_argument("--rolling-lookahead-periods", type=int, default=6)
    parser.add_argument("--skip-operational-baselines", action="store_true")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--csv", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = PortfolioScalingSettings(
        asset_counts=tuple(args.asset_counts),
        horizon_periods=args.horizon_periods,
        dadp_state_grid_points=args.state_grid_points,
        dadp_action_grid_points=args.action_grid_points,
        coordination_iterations=args.coordination_iterations,
        time_limit_seconds=args.time_limit_seconds,
        rolling_lookahead_periods=args.rolling_lookahead_periods,
        include_operational_baselines=not args.skip_operational_baselines,
    )
    report = run_portfolio_scaling(
        generate_portfolio_scaling_cases(
            args.seeds,
            asset_counts=args.asset_counts,
            horizon_periods=args.horizon_periods,
        ),
        settings,
    )
    if args.json:
        report.write_json(args.json)
    if args.csv:
        report.write_csv(args.csv)
    print(json.dumps({
        "summaries": [item.__dict__ for item in report.summaries],
        "exact_sanity": (
            report.exact_sanity.__dict__ if report.exact_sanity else None
        ),
        "json": str(args.json) if args.json else None,
        "csv": str(args.csv) if args.csv else None,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
