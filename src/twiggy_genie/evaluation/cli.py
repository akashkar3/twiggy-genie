"""Command-line interface for the M6 evaluation framework."""

from __future__ import annotations

import argparse
import asyncio

from .runner import (
    EvaluationOptions,
    print_terminal_summary,
    run_evaluation,
    write_json_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="twiggy-genie evaluation")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--scenario-id", action="append", type=int, default=[])
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--json-report", default=None)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--mcp-url", default="http://127.0.0.1:8000/mcp")
    parser.add_argument("--input-usd-per-million", type=float, default=None)
    parser.add_argument("--output-usd-per-million", type=float, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = asyncio.run(
            run_evaluation(
                EvaluationOptions(
                    mode=args.mode,
                    limit=args.limit,
                    scenario_ids=tuple(args.scenario_id),
                    timeout_seconds=args.timeout,
                    data_dir=args.data_dir,
                    api_url=args.api_url,
                    mcp_url=args.mcp_url,
                    input_usd_per_million=args.input_usd_per_million,
                    output_usd_per_million=args.output_usd_per_million,
                )
            )
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Evaluation could not start: {type(exc).__name__}: {exc}")
        return 2

    print_terminal_summary(report)
    if args.json_report:
        write_json_report(report, args.json_report)
        print(f"JSON report written to {args.json_report}")
    return 0 if report.failed_scenarios == 0 else 1
