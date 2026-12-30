"""Run the controlled long-duration Bayesian-DADP robustness sweep."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.modules.energy_storage.optimization.benchmarks.dadp_robustness import (  # noqa: E402
    FIRST_BATCH_EXPERIMENTS,
    FULL_EXPERIMENTS,
    DADPRobustnessResult,
    aggregate_dadp_robustness,
    run_dadp_robustness,
)
from app.modules.energy_storage.optimization.benchmarks.portfolio_scaling import (  # noqa: E402
    PortfolioScalingSettings,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test whether the long-duration DADP result is robust."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--preset", choices=("first-batch", "full"), default="first-batch"
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        help="Optional experiment names selected from the chosen preset.",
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
    parser.add_argument("--time-limit-seconds", type=int, default=30)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--csv", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    experiments = (
        FIRST_BATCH_EXPERIMENTS if args.preset == "first-batch" else FULL_EXPERIMENTS
    )
    if args.experiments:
        requested = set(args.experiments)
        known = {item.name for item in experiments}
        unknown = requested - known
        if unknown:
            raise SystemExit(f"unknown experiments: {', '.join(sorted(unknown))}")
        experiments = tuple(item for item in experiments if item.name in requested)
    settings = PortfolioScalingSettings(
        asset_counts=(3,),
        horizon_periods=48,
        dadp_state_grid_points=args.state_grid_points,
        dadp_action_grid_points=args.action_grid_points,
        coordination_iterations=args.coordination_iterations,
        coordination_method=args.coordination_method,
        adaptive_portfolio_cuts=args.adaptive_portfolio_cuts,
        time_limit_seconds=args.time_limit_seconds,
        include_fixed_rolling_baselines=False,
    )
    checkpoint_dir = args.checkpoint_dir or (
        Path(__file__).resolve().parents[2]
        / "work"
        / "dadp-robustness-checkpoints"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    seed_results = []
    for experiment in experiments:
        effective_settings = replace(
            settings,
            rolling_lookahead_periods=experiment.rolling_lookahead_periods,
        )
        for seed in args.seeds:
            checkpoint = checkpoint_dir / f"{experiment.name}-seed-{seed}.json"
            signature = json.loads(json.dumps({
                "schema_version": 1,
                "experiment": asdict(experiment),
                "seed": seed,
                "settings": asdict(effective_settings),
            }))
            cached = None
            if checkpoint.exists() and not args.no_resume:
                candidate = json.loads(checkpoint.read_text(encoding="utf-8"))
                if candidate.get("signature") == signature:
                    cached = DADPRobustnessResult(**candidate["summary"])
            if cached is not None:
                summary = cached
                print(
                    f"resumed {experiment.name} seed {seed} from {checkpoint}",
                    flush=True,
                )
            else:
                print(f"running {experiment.name} seed {seed}", flush=True)
                ((summary, report),) = run_dadp_robustness(
                    [seed], [experiment], settings
                )
                checkpoint_payload = {
                    "signature": signature,
                    "summary": asdict(summary),
                    "detailed_report": report.to_dict(),
                }
                temporary = checkpoint.with_suffix(".json.tmp")
                temporary.write_text(
                    json.dumps(checkpoint_payload, indent=2), encoding="utf-8"
                )
                temporary.replace(checkpoint)
                print(f"saved {checkpoint}", flush=True)
            seed_results.append((seed, summary))
    aggregates = aggregate_dadp_robustness(seed_results)
    success_rule = (
        "pass when median saving is at least 5%, worst seed is not more than "
        "1% worse, no seed adds expected shortage, maximum physical residual "
        "is at most 1e-8 MWh, and maximum finite-grid dual gap is at most 5%"
    )
    payload = {
        "success_rule": success_rule,
        "checkpoint_dir": str(checkpoint_dir),
        "aggregate_results": [asdict(item) for item in aggregates],
        "seed_results": [
            {"seed": seed, **asdict(summary)}
            for seed, summary in seed_results
        ],
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        rows = [asdict(item) for item in aggregates]
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({
        "success_rule": success_rule,
        "aggregate_results": payload["aggregate_results"],
        "checkpoint_dir": str(checkpoint_dir),
        "json": str(args.json) if args.json else None,
        "csv": str(args.csv) if args.csv else None,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
