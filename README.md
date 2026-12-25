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

## M6 evaluation framework

Run the deterministic offline evaluation (no OpenAI key or network calls):

```powershell
py -3.13 -m twiggy_genie eval --mode offline --limit 40 --json-report evaluation-report.json
```

Run 25 or more scenarios with an explicit local limit:

```powershell
py -3.13 -m twiggy_genie eval --mode offline --limit 25 --json-report evaluation-offline.json
```

Live evaluation requires a running Twiggy API/MCP endpoint and `OPENAI_API_KEY`:

```powershell
py -3.13 -m twiggy_genie eval --mode live --limit 40 --api-url http://127.0.0.1:8000 --mcp-url http://127.0.0.1:8000/mcp --json-report evaluation-live.json
```

Optional usage-based cost estimation is available only with defensible per-million-token prices:



The report includes timestamp, mode, executed/passed/failed counts, success percentage,
policy violation categories, average tool calls, average latency, failure details,
scenario IDs, and API cost status. Offline mode is deterministic and must not be interpreted
as a live end-to-end success result. Live mode provisions a fresh evaluation token/profile
for each scenario and never uses server-side policy bypasses. Tokens are not written to reports.

API cost remains `unavailable` unless usage is returned by the API and both input/output
pricing values are supplied. No pricing estimate is fabricated. Live failures and timeouts
are reported as failed scenario executions.
