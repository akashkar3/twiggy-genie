"""Command-line entry point for the Twiggy Genie MCP server and evaluation framework."""

import sys


def main() -> None:
    """Run an evaluation subcommand or the MCP server by default."""
    if len(sys.argv) > 1 and sys.argv[1] in {"eval", "evaluation"}:
        from twiggy_genie.evaluation.cli import main as evaluation_main

        raise SystemExit(evaluation_main(sys.argv[2:]))

    from twiggy_genie.server import create_server

    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
