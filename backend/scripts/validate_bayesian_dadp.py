"""Run the research-only Bayesian-DADP out-of-sample benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.modules.energy_storage.optimization.benchmarks.validation import (  # noqa: E402
    ValidationSettings,
    generate_validation_cases,
    run_validation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Bayesian DADP with joint DP and rolling baselines."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(6)))
    parser.add_argument("--state-grid-points", type=int, default=17)
    parser.add_argument("--action-grid-points", type=int, default=9)
    parser.add_argument("--coordination-iterations", type=int, default=80)
    parser.add_argument("--time-limit-seconds", type=int, default=30)
    parser.add_argument("--skip-operational-baselines", action="store_true")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--csv", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = ValidationSettings(
        dadp_state_grid_points=args.state_grid_points,
        dadp_action_grid_points=args.action_grid_points,
        coordination_iterations=args.coordination_iterations,
        time_limit_seconds=args.time_limit_seconds,
        include_operational_baselines=not args.skip_operational_baselines,
    )
    report = run_validation(generate_validation_cases(args.seeds), settings)
    if args.json:
        report.write_json(args.json)
    if args.csv:
        report.write_csv(args.csv)
    print(json.dumps({
        "summaries": [summary.__dict__ for summary in report.summaries],
        "acceptance": report.acceptance.__dict__,
        "json": str(args.json) if args.json else None,
        "csv": str(args.csv) if args.csv else None,
    }, indent=2))
    return 0 if report.acceptance.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
