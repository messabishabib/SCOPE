"""Run research-only Bayesian-DADP portfolio scaling checks."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.modules.energy_storage.optimization.benchmarks.portfolio_scaling import (  # noqa: E402
    PortfolioScalingSettings,
    PortfolioScalingReport,
    combine_portfolio_scaling_reports,
    generate_long_duration_scarcity_cases,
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
    parser.add_argument(
        "--case-design",
        choices=("scaling", "long-duration-scarcity"),
        default="scaling",
    )
    parser.add_argument("--state-grid-points", type=int, default=17)
    parser.add_argument("--action-grid-points", type=int, default=9)
    parser.add_argument("--coordination-iterations", type=int, default=80)
    parser.add_argument(
        "--coordination-method",
        choices=("subgradient", "polyak"),
        default="subgradient",
    )
    parser.add_argument("--adaptive-portfolio-cuts", action="store_true")
    parser.add_argument("--reuse-recourse-solver", action="store_true")
    parser.add_argument("--time-limit-seconds", type=int, default=30)
    parser.add_argument("--rolling-lookahead-periods", type=int, default=6)
    parser.add_argument("--skip-operational-baselines", action="store_true")
    parser.add_argument("--skip-fixed-rolling-baselines", action="store_true")
    parser.add_argument("--heterogeneous-assets", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--no-resume", action="store_true")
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
        coordination_method=args.coordination_method,
        adaptive_portfolio_cuts=args.adaptive_portfolio_cuts,
        reuse_recourse_solver=args.reuse_recourse_solver,
        time_limit_seconds=args.time_limit_seconds,
        rolling_lookahead_periods=args.rolling_lookahead_periods,
        include_operational_baselines=not args.skip_operational_baselines,
        include_fixed_rolling_baselines=not args.skip_fixed_rolling_baselines,
    )
    cases = (
        generate_long_duration_scarcity_cases(
            args.seeds,
            asset_counts=args.asset_counts,
            heterogeneous_assets=args.heterogeneous_assets,
            case_label=("heterogeneous" if args.heterogeneous_assets else "baseline"),
        )
        if args.case_design == "long-duration-scarcity"
        else generate_portfolio_scaling_cases(
            args.seeds,
            asset_counts=args.asset_counts,
            horizon_periods=args.horizon_periods,
        )
    )
    checkpoint_dir = args.checkpoint_dir or (
        Path(__file__).resolve().parents[2]
        / "work"
        / "dadp-portfolio-checkpoints"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for case in cases:
        checkpoint = checkpoint_dir / f"{case.case_id}.json"
        signature = json.loads(json.dumps({
            "schema_version": 3,
            "case_id": case.case_id,
            "seed": case.seed,
            "parameters": case.parameters,
            "project": case.project.model_dump(mode="json"),
            "observation_noise_std_fraction": case.observation_noise_std_fraction,
            "belief_std_fraction": case.belief_std_fraction,
            "settings": asdict(settings),
        }))
        cached = None
        if checkpoint.exists() and not args.no_resume:
            candidate = json.loads(checkpoint.read_text(encoding="utf-8"))
            if candidate.get("signature") == signature:
                cached = PortfolioScalingReport.from_dict(candidate["report"])
        if cached is not None:
            case_report = cached
            print(f"resumed {case.case_id} from {checkpoint}", flush=True)
        else:
            print(f"running {case.case_id}", flush=True)
            case_report = run_portfolio_scaling([case], settings)
            temporary = checkpoint.with_suffix(".json.tmp")
            temporary.write_text(json.dumps({
                "signature": signature,
                "report": case_report.to_dict(),
            }, indent=2), encoding="utf-8")
            temporary.replace(checkpoint)
            print(f"saved {checkpoint}", flush=True)
        reports.append(case_report)
    report = combine_portfolio_scaling_reports(reports)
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
        "checkpoint_dir": str(checkpoint_dir),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
