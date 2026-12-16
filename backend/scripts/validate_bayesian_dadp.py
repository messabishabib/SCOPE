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
    run_benchmark_convergence,
    run_validation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Bayesian DADP with joint DP and rolling baselines."
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+",
        help="Explicit seeds; overrides --seed-start and --seed-count.",
    )
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed-count", type=int, default=6)
    parser.add_argument(
        "--horizon-periods", type=int, default=3,
        help="Validation horizon; the controlled benchmark requires at least 3 periods.",
    )
    parser.add_argument("--benchmark-grid-points", type=int, default=9)
    parser.add_argument(
        "--benchmark-quadrature-points", type=int, choices=(1, 3, 5), default=5,
        help="Gaussian quadrature nodes per informative observation channel.",
    )
    parser.add_argument("--state-grid-points", type=int, default=17)
    parser.add_argument("--action-grid-points", type=int, default=9)
    parser.add_argument("--coordination-iterations", type=int, default=80)
    parser.add_argument("--time-limit-seconds", type=int, default=30)
    parser.add_argument("--skip-zero-coordination", action="store_true")
    parser.add_argument("--skip-operational-baselines", action="store_true")
    parser.add_argument(
        "--misspecified-beliefs", action="store_true",
        help="Stress test random likelihood widths instead of matching injected noise.",
    )
    parser.add_argument(
        "--convergence-grids", type=int, nargs="+",
        help="Also audit the finite-grid benchmark, for example 9 17 25.",
    )
    parser.add_argument(
        "--convergence-seeds", type=int, nargs="+",
        help="Representative seeds for the convergence audit (default: first validation seed).",
    )
    parser.add_argument("--json", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--convergence-json", type=Path)
    parser.add_argument("--convergence-csv", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.seed_count < 1:
        raise SystemExit("--seed-count must be at least one")
    if args.horizon_periods < 3:
        raise SystemExit("--horizon-periods must be at least three")
    seeds = args.seeds or list(range(args.seed_start, args.seed_start + args.seed_count))
    settings = ValidationSettings(
        benchmark_state_grid_points=args.benchmark_grid_points,
        benchmark_quadrature_points=args.benchmark_quadrature_points,
        dadp_state_grid_points=args.state_grid_points,
        dadp_action_grid_points=args.action_grid_points,
        coordination_iterations=args.coordination_iterations,
        time_limit_seconds=args.time_limit_seconds,
        include_zero_coordination=not args.skip_zero_coordination,
        include_operational_baselines=not args.skip_operational_baselines,
    )
    report = run_validation(
        generate_validation_cases(
            seeds,
            calibrated_beliefs=not args.misspecified_beliefs,
            horizon_periods=args.horizon_periods,
        ),
        settings,
    )
    if args.json:
        report.write_json(args.json)
    if args.csv:
        report.write_csv(args.csv)
    convergence = None
    if args.convergence_grids:
        convergence_seeds = args.convergence_seeds or [seeds[0]]
        convergence = run_benchmark_convergence(
            generate_validation_cases(
                convergence_seeds, horizon_periods=args.horizon_periods
            ),
            args.convergence_grids,
        )
        if args.convergence_json:
            convergence.write_json(args.convergence_json)
        if args.convergence_csv:
            convergence.write_csv(args.convergence_csv)
    elif args.convergence_json or args.convergence_csv or args.convergence_seeds:
        raise SystemExit("--convergence-grids is required for convergence outputs or seeds")

    print(json.dumps({
        "summaries": [summary.__dict__ for summary in report.summaries],
        "stratum_summaries": [summary.__dict__ for summary in report.stratum_summaries],
        "acceptance": report.acceptance.__dict__,
        "benchmark_convergence": convergence.to_dict() if convergence else None,
        "json": str(args.json) if args.json else None,
        "csv": str(args.csv) if args.csv else None,
        "convergence_json": (
            str(args.convergence_json) if args.convergence_json else None
        ),
        "convergence_csv": (
            str(args.convergence_csv) if args.convergence_csv else None
        ),
    }, indent=2))
    return 0 if report.acceptance.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
