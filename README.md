# Twiggy Genie

Twiggy Genie is an AI-powered food ordering backend and agent built around the
[Model Context Protocol (MCP)](https://modelcontextprotocol.io/) for the India AI
Open Round 2 challenge. It combines an authenticated FastAPI commerce API, afeature flag
PostgreSQL-backed cart/order engine, an authenticated Streamable HTTP MCP server,
a multi-turn OpenAI Responses agent, deterministic safety guardrails, and an
evaluation framework covering 40 intent scenarios.

> **Deployment status:** Deployed and publicly accessible at https://twiggy-genie-olyy.onrender.com/. The application is hosted on Render and uses Neon PostgreSQL.

## Implemented Features

- **Authentication & isolation (M1):** Evaluation-user provisioning via
  `POST /api/eval/token`, SHA-256-hashed opaque bearer tokens with expiry and
  revocation support, and per-user data isolation across PostgreSQL tables and
  API/MCP handlers.
- **Commerce API (M2):** Authenticated restaurant search and menu endpoints with
  profile-locked dietary, allergen, Jain, spice, and per-dish price filters;
  persistent single-restaurant carts; dish ETA lookup using supplied travel
  minutes; order preview, creation, listing, detail, tracking, and cancellation
  with strict linear lifecycle transitions.
- **Remote MCP server (M3):** Streamable HTTP MCP server mounted at `/mcp` with
  bearer authentication middleware and 8 strictly typed tools.
- **Multi-turn AI agent (M4):** OpenAI Responses loop (`gpt-4o-mini`) with
  bounded conversation history, intent-based tool selection (`search_restaurants`
  on remote MCP, `find_restaurants` on local stdio MCP), preview-before-place
  enforcement, and explicit approval callbacks.
- **Safety guardrails (M5):** Code-enforced dietary, allergen, and Jain rules;
  restaurant openness checks; soft default-budget warnings (`default_budget_rupees`,
  `exceeds_default_budget`); independent `> ₹2,000` high-value confirmation;
  and omission of untrusted restaurant `description` text from tool payloads.
- **Evaluation framework (M6):** Deterministic offline runner and live API/MCP
  runner across 40 scenarios (`twiggy_genie_v1/intents.json`) with success rate,
  policy-violation categories, tool-call counts, latency, and honest API cost
  reporting.

## Technology Stack

- **Language:** Python 3.11+
- **API & MCP:** FastAPI, Uvicorn, `mcp` (FastMCP / Streamable HTTP)
- **Database & Migrations:** PostgreSQL (`psycopg` v3), SQLAlchemy 2.0, Alembic
- **Validation & Config:** Pydantic v2 (strict schemas), `python-dotenv`
- **AI Client:** OpenAI Python SDK (`responses` API, `gpt-4o-mini`)
- **Quality & Testing:** pytest, pytest-asyncio, httpx, Ruff

See [ARCHITECTURE.md](ARCHITECTURE.md) for layers, request flows, and safety
enforcement details.

## Installation & Local Setup

Use Python 3.11 or later from the repository root (`D:\new_ai_project`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

On Windows machines using the Python launcher, replace `python` with `py -3.13`
(or your installed Python 3.11+ version).

## Environment Variables

Copy `.env.example` to a local `.env` file and populate values locally. Do not
commit `.env` or share credentials.

| Variable | Purpose | Required For |
| --- | --- | --- |
| `DATABASE_URL` | PostgreSQL connection URL using `postgresql+psycopg://...` | API, remote MCP, Alembic migrations |
| `AUTH_TOKEN_TTL_MINUTES` | Positive integer bearer-token TTL (defaults to `720`) | Token issuance |
| `OPENAI_API_KEY` | OpenAI API key | Agent CLI and `--mode live` evaluation |
| `TWIGGY_MCP_URL` *(or `MCP_SERVER_URL`)* | Remote Streamable HTTP MCP URL (e.g. `http://127.0.0.1:8000/mcp`) | Remote agent client |
| `TWIGGY_MCP_BEARER_TOKEN` *(or `TWIGGY_BEARER_TOKEN` / `MCP_BEARER_TOKEN`)* | Bearer token for the remote MCP server | Remote agent client |
| `TEST_DATABASE_URL` | Disposable PostgreSQL URL whose database name starts with `test_` or `twiggy_test` | DB-backed integration tests |
| `TWIGGY_DATA_DIR` | Listed in `.env.example`; **not currently read from env** by `DatasetRepository` (defaults to `twiggy_genie_v1/`) | Optional / future |

`get_engine()` in `src/twiggy_genie/db/session.py` calls
`load_dotenv(..., override=False)` so process environment variables take
precedence over `.env`. `alembic/env.py` reads `DATABASE_URL` directly from the
process environment and does **not** load `.env`.

## Feature Flags

No dedicated runtime feature flags are currently implemented. Core functionality is enabled through the application configuration and environment variables documented above.

## PostgreSQL Setup & Migrations (Instructions Only)

Ensure a PostgreSQL instance is running and `DATABASE_URL` uses the
`postgresql+psycopg` driver. Export `DATABASE_URL` in your shell before running
Alembic:

```powershell
$env:DATABASE_URL = "postgresql+psycopg://<username>:<password>@localhost:5432/twiggy_genie"
alembic upgrade head
```

Current migration chain (`alembic/versions/`):
1. `0001_users_profiles_auth_tokens` — `users`, `user_profiles`, `auth_tokens`
2. `0002_commerce` — `carts`, `cart_items`, `orders`, `order_items`
3. `0003_order_confirmations` — `order_confirmations`
4. `0004_high_value_confirmations` — `high_value_confirmed_at` column

## Starting the API & Remote MCP Server

```powershell
uvicorn twiggy_genie.api.app:app --host 127.0.0.1 --port 8000
```

If `DATABASE_URL` is missing or invalid when a DB-backed route is called, the
API returns HTTP `503` with `{"detail": "Database configuration is unavailable."}`
without exposing connection strings or credentials.

### REST Endpoints

**Public:**
- `GET /health` — liveness check (`{"status": "ok"}`, no DB access)
- `POST /api/eval/token` — create a fresh evaluation account/profile and return `{"token": "<bearer_token>"}`

**Authenticated (`Authorization: Bearer <token>`):**
- `GET /api/restaurants` — filters: `city`, `cuisine`, `diet`, `excluded_allergens`, `jain_only`, `max_price_rupees` *(per-dish ceiling)*
- `GET /api/restaurants/{restaurant_id}/menu` — filters: `diet`, `excluded_allergens`, `jain_only`, `spice_min`, `spice_max`, `max_price_rupees`
- `GET /api/dishes/{dish_id}/eta` — optional `travel_minutes` (`>= 0`); returns `eta_minutes: null` and `estimate_available: false` when omitted
- `POST /api/cart` — create or return active cart
- `GET /api/cart` — view active cart (includes soft budget fields)
- `POST /api/cart/items` — add dish (`dish_id`, `quantity`)
- `PATCH /api/cart/items/{dish_id}` — replace item quantity
- `DELETE /api/cart/items/{dish_id}` — remove item
- `DELETE /api/cart` — clear active cart
- `POST /api/orders/preview` — create expiring confirmation snapshot (optional `{"high_value_confirmed": true|false}`)
- `POST /api/orders` — create order (optional `{"confirmation_id": "<uuid>"}`; orders `> ₹2,000` require a confirmed preview)
- `GET /api/orders` — list authenticated user's orders
- `GET /api/orders/{order_id}` — get owned order details
- `GET /api/orders/{order_id}/track` — get owned order status and timestamp
- `POST /api/orders/{order_id}/cancel` — cancel owned order unless `DELIVERED` or `CANCELLED`

### Creating a Test User / Evaluation Token

No default credentials exist. Provision an isolated evaluation user via the API
and reuse the returned bearer token locally (do not commit or log tokens):

```powershell
$body = @{
  profile = @{
    diet = "veg"
    allergens = @("peanut")
    city = "Bengaluru"
    budget = 500
    address = "Sample local test address"
  }
} | ConvertTo-Json -Depth 4

Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/eval/token" `
  -ContentType "application/json" `
  -Body $body
```

Normal password-based account registration/login/logout and `GET`/`PATCH /api/profile`
endpoints are not implemented in this version.

## Remote MCP Endpoint & Tools

The Streamable HTTP MCP server is mounted at `/mcp` and protected by bearer
authentication middleware (`Authorization: Bearer <token>`). Missing or invalid
tokens receive HTTP `401` (`invalid_token`).

The remote MCP server exposes exactly **8 typed tools**:

1. `search_restaurants` — profile-enforced restaurant discovery (`city` must match profile city)
2. `get_menu` — menu lookup revalidated against profile diet, Jain, and allergen rules
3. `add_to_cart` — typed `CartItemInput` (`dish_id`, `quantity`); server derives prices
4. `view_cart` — active persistent cart summary for the authenticated user
5. `preview_order` — expiring snapshot and `confirmation_id` (`high_value_confirmed` flag for `> ₹2,000`)
6. `place_order` — typed `PlaceOrderInput` (`confirmation_id` only); consumes valid, unused, unexpired confirmation
7. `track_order` — typed `TrackOrderInput` (`order_id`); ownership-checked status lookup
8. `cancel_order` — typed `CancelOrderInput` (`order_id`); ownership- and lifecycle-checked cancellation

A legacy local stdio MCP server (`python -m twiggy_genie`) also exists with
read-only catalog tools (`find_restaurants`, `get_menu`, `check_restaurant_open`,
`calculate_total`, `calculate_eta`) and in-memory cart tools.

### Running the Interactive Agent Client

With `OPENAI_API_KEY`, `TWIGGY_MCP_URL`, and `TWIGGY_MCP_BEARER_TOKEN` set in
your local environment or `.env`:

```powershell
python -m twiggy_genie.client
```

Without `TWIGGY_MCP_URL`, the client connects to the local stdio MCP server.

## Evaluation Framework (M6)

Offline evaluation uses the deterministic simulator with no OpenAI key or
network calls:

```powershell
python -m twiggy_genie eval --mode offline --limit 40 --json-report evaluation-offline.json
```

Run at least the 25-scenario competition minimum:

```powershell
python -m twiggy_genie eval --mode offline --limit 25 --json-report evaluation-offline-25.json
```

Live evaluation requires a running API/MCP server, PostgreSQL, and
`OPENAI_API_KEY` (it provisions a fresh evaluation token per scenario and does
not write tokens to reports):

```powershell
python -m twiggy_genie eval --mode live --limit 25 `
  --api-url http://127.0.0.1:8000 `
  --mcp-url http://127.0.0.1:8000/mcp `
  --json-report evaluation-live.json
```

Optional token-cost estimation requires **both** positive per-million prices:

```powershell
--input-usd-per-million <rate> --output-usd-per-million <rate>
```

Without reported token usage and both pricing flags, `api_cost.status` remains
`unavailable` (no cost estimate is fabricated).

### Evaluation Evidence & Limitations

- **Offline mode** is deterministic and must not be reported as live end-to-end
  model performance.
- **Known dataset limitations** in `twiggy_genie_v1/` (preserved unmodified):
  - Scenario 5 (`order 10 paneer biryanis for the office`, Pune, `budget: 400`)
    has no matching paneer biryani dish in Pune, and the offline simulator also
    applies `profile.budget` (`400`) as a ceiling.
  - Scenarios 20 and 34 (`a dessert under 150`, Mumbai and Hyderabad) have no
    matching veg dessert dishes in those cities. Current scoring treats
    no-match observations honestly instead of counting false allergen/total
    violations.
- **Live evaluation limitations:**
  - `LiveScenarioExecutor` intentionally uses an approval callback that always
    returns `False`, so live scenarios verify preview/safety behavior without
    automatically placing real orders.
  - Prompt-injection resistance is reported as `True` only when backed by
    observable tool-call or server-side safety evidence; otherwise `None`
    (unverified) or `False` (violation/bypass attempt).
  - Previous local live smoke attempts failed with HTTP `500` on
    `POST /api/eval/token` prior to adding `.env` loading in `db/session.py` and
    safe `503` handling. Live evaluation has **not** yet been re-run against a
    verified PostgreSQL instance.

## Testing & Code Quality

```powershell
# Linting
python -m ruff check src tests

# Unit and evaluation tests (no PostgreSQL or OpenAI key required)
python -m pytest tests/unit tests/evaluation -q

# Integration tests (requires dedicated disposable TEST_DATABASE_URL)
$env:TEST_DATABASE_URL = "postgresql+psycopg://<username>:<password>@localhost:5432/twiggy_test"
python -m pytest tests/integration -q
```

### Latest Test Results

- **455 tests passed**
- **47 tests skipped**
- Test framework: `pytest`
- Code quality: Ruff linting and formatting checks completed successfully.

## Container Build (Local Preparation)

A minimal `Dockerfile` and `.dockerignore` are provided for packaging the API
and remote MCP server without bundling PostgreSQL or secrets:

```powershell
docker build -t twiggy-genie-api .
docker run --rm -p 8000:8000 -e DATABASE_URL="postgresql+psycopg://..." twiggy-genie-api
```

Set `PORT` if your host requires a port other than `8000`. Run
`alembic upgrade head` against your external PostgreSQL database separately.

## Current Limitations


- No password-based auth endpoints (`register`/`login`/`logout`) or profile
  read/update REST routes (`GET`/`PATCH /api/profile`).
- `TWIGGY_DATA_DIR` in `.env.example` is not currently read from the environment
  by `DatasetRepository`.
- `POST /api/orders` allows low-value (`<= ₹2,000`) creation without a
  `confirmation_id`; MCP `place_order` always requires one.
- `preview_order` accepts `high_value_confirmed=True` on a single call when
  called directly over REST/MCP (the agent loop still gates it behind
  `approval_callback`).
- ETA requires caller-supplied `travel_minutes`; no geospatial routing is
  implemented.
- `default_budget_rupees` is surfaced as a soft recommendation on carts and
  previews and does not block orders.
- Live M6 evaluation and DB-backed integration tests remain unverified until
  run against a live PostgreSQL database (and approved OpenAI quota for live
  evaluation).
