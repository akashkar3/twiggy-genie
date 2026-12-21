"""Command-line entry point for the Twiggy Genie MCP server."""

from twiggy_genie.server import create_server


def main() -> None:
    """Run the MCP server over stdio for a local MCP host."""
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
