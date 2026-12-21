# Twiggy Genie

Twiggy Genie is a learning project for an AI-powered food ordering agent built
around the Model Context Protocol (MCP). The initial project skeleton separates
protocol adapters, application workflows, domain rules, and dataset access so
each part can be understood and developed independently.

## Project status

Phases 1–3 establish the package layout, validated dataset loading, and
deterministic catalog and calculation workflows. MCP tools, LLM integration,
cart management, and external service integrations are not implemented yet.

## Dataset

The supplied seed datasets remain in `twiggy_genie_v1/`. The application is
configured to use that directory by default. Set `TWIGGY_DATA_DIR` to select a
different data directory when needed; this setting points to a directory and
does not copy or modify its files.

## Development setup

Use Python 3.11 or later. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

The `.env.example` file documents an optional local setting. The current
skeleton reads `TWIGGY_DATA_DIR` from the process environment; a future
configuration phase can add `.env` loading if needed. No LLM API key is needed
for this phase.

See [docs/architecture.md](docs/architecture.md) for the package layers and
planned request flow.
