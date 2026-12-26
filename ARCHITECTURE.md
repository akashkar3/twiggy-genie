# Twiggy Genie Architecture

This document describes the actual implemented architecture in
`src/twiggy_genie/`. For setup, commands, and limitations, see
[README.md](README.md).

## Layer Overview

```text
src/twiggy_genie/
├── api/                 # FastAPI app, bearer auth dependency, REST routes
│   ├── app.py
│   ├── dependencies.py
│   └── routes/          # evaluation, catalog, cart, order
├── remote_mcp.py        # Authenticated Streamable HTTP MCP server (/mcp, 8 tools)
├── server.py            # Legacy local stdio MCP server
├── tools/               # Legacy stdio MCP tools & OpenAI strict schema adapter
├── agent.py             # OpenAI Responses multi-turn agent loop & dispatch gates
├── client.py            # Interactive CLI client (remote HTTP MCP or local stdio)
├── application/         # Use-case services (auth, ordering, cart, order lifecycle)
├── domain/              # Pydantic models, pure safety/budget/ETA policies
├── data/                # Validated JSON dataset repositories (twiggy_genie_v1/)
├── db/                  # SQLAlchemy 2.0 ORM models, config, lazy engine/sessions
├── schemas/             # Strict Pydantic REST request/response DTOs
├── evaluation/          # M6 offline & live runners, scorer, models, CLI
├── config.py            # OpenAI & remote MCP environment settings
└── __main__.py          # Entry point: `eval` subcommand or stdio MCP server
```

### Responsibilities by Layer

- **API (`api/`):** Owns HTTP routing, Pydantic validation, bearer-token
  dependency resolution (`get_authenticated_principal`), `GET /health`, and safe
  error mapping (including `DatabaseConfigurationError` → HTTP `503`).
- **Remote MCP (`remote_mcp.py`):** Exposes exactly 8 typed tools over
  Streamable HTTP at `/mcp` (`stateless_http=True`, `json_response=True`). An
  HTTP middleware validates opaque bearer tokens before requests enter MCP.
  Fresh MCP app/session-manager state is created inside the FastAPI lifespan.
- **Application (`application/`):** Coordinates transactional workflows and
  enforces authorization/ownership:
  - `auth.py` — `EvaluationTokenService` and `BearerTokenAuthenticator`
  - `ordering.py` — read-only catalog search, menu filtering, openness checks,
    line totals, and ETA calculation
  - `persistent_cart.py` — row-locked, single-restaurant, user-owned PostgreSQL
    carts with dataset-derived prices and soft budget status
  - `order_management.py` — expiring one-time `OrderConfirmation` previews,
    cart fingerprinting, high-value confirmation enforcement, order placement,
    and linear status transitions (`PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED`, plus cancellation prior to `DELIVERED`/`CANCELLED`)
  - `cart.py` — legacy in-memory cart service for the local stdio MCP server
- **Domain (`domain/`):** Pure, storage-independent models (`Restaurant`,
  `Dish`, `Cart`, `IntentRecord`) and deterministic policies (`filter_dishes`,
  `filter_restaurants`, `ensure_restaurant_is_open`, `calculate_total`,
  `calculate_eta_minutes`, `resolve_profile_policy`,
  `validate_profile_allergens`, `evaluate_budget_status`).
- **Data (`data/`):** Loads and validates `restaurants.json`, `dishes.json`,
  and `intents.json` from `twiggy_genie_v1/` (checking duplicate IDs and dish
  `restaurant_id` referential integrity).
- **Database (`db/`):** PostgreSQL-only (`postgresql+psycopg`) SQLAlchemy 2.0
  models and lazy cached engine/session factory. `get_engine()` loads `.env`
  with `override=False`; `DatabaseSettings.from_environment()` reads only from
  the process environment.
- **Agent & Client (`agent.py`, `client.py`, `tools/openai_adapter.py`):**
  Converts discovered MCP JSON schemas to strict OpenAI Responses function
  tools, classifies intent, restricts ordinary requests to `tool_choice="none"`,
  forces discovery using `resolve_discovery_tool_name(...)` (preferring
  `search_restaurants` and falling back to `find_restaurants`), limits loops to
  5 iterations, and gates mutating calls behind confirmation and approval checks.
- **Evaluation (`evaluation/`):** Executes `twiggy_genie_v1/intents.json`
  through either `OfflineScenarioExecutor` (deterministic catalog simulator) or
  `LiveScenarioExecutor` (token provisioning → Streamable HTTP MCP → agent
  loop) and scores observations strictly via `score_scenario(...)`.

## Core Request & Data Flows

### 1. REST Commerce Flow

```text
Client
  -> Authorization: Bearer <token>
  -> api/dependencies.py (SHA-256 lookup, active & unexpired check)
  -> route handler (api/routes/*.py)
  -> application service (OrderingService / PersistentCartService / PersistentOrderService)
  -> domain/policies.py + data/repository.py (trusted catalog & prices)
  -> PostgreSQL (carts, cart_items, order_confirmations, orders, order_items)
  <- strict Pydantic DTO response
```

### 2. Remote MCP + AI Agent Flow

```text
User prompt
  -> agent.py (ConversationStore, intent classification, tool_choice policy)
  -> OpenAI Responses API (gpt-4o-mini, strict converted MCP tool schemas)
  -> confirmation check (place_order) & approval_callback gate
  -> Streamable HTTP POST /mcp (Authorization: Bearer <token>)
  -> authenticate_mcp_requests middleware
  -> FastMCP typed tool handler (remote_mcp.py)
  -> application service + domain policies + PostgreSQL / dataset
  <- structured JSON tool output serialized back to the Responses loop
```

### 3. Order Confirmation & High-Value Lifecycle

```text
add_to_cart (open restaurant, profile diet/allergen/Jain checks, single restaurant)
  -> preview_order
       - recalculates authoritative prices and total from dataset
       - computes SHA-256 cart fingerprint (restaurant_id + sorted dish_id:qty)
       - sets high_value_confirmation_required = (total > 2000)
       - persists expiring OrderConfirmation (default TTL: 10 minutes)
       - records high_value_confirmed_at only when high_value_confirmed=True
  -> [if total > ₹2,000] renewed preview_order(high_value_confirmed=True)
       - gated by approval_callback in agent.py
  -> place_order(confirmation_id)
       - row-locks OrderConfirmation (with_for_update)
       - checks existence, ownership, unused (used_at is NULL), unexpired
       - enforces high_value_confirmed_at when total > ₹2,000
       - re-locks active cart; verifies cart_id, restaurant_id, fingerprint, total
       - re-checks restaurant openness, diet/allergen/Jain rules, and address
       - creates Order + immutable OrderItem snapshots, checks out cart,
         and marks confirmation used_at in the same transaction
```

## Authentication & Per-User Isolation

- `POST /api/eval/token` atomically creates a `User` (`account_type="evaluation"`,
  `password_hash=None`), a `UserProfile`, and an `AuthToken` storing only the
  64-character SHA-256 digest (`token_hash`).
- Raw bearer tokens are generated via `secrets.token_urlsafe(32)`, returned once,
  and never stored in plaintext or written to evaluation reports.
- Both REST routes (`get_authenticated_principal`) and `/mcp` middleware derive
  user identity solely from `BearerTokenAuthenticator.authenticate(...)`,
  rejecting missing, malformed, unknown, revoked, or expired tokens with `401`.
- Database constraints reinforce isolation and integrity:
  - Partial unique index `uq_carts_one_active_per_user` (one active cart/user)
  - Check constraints on `account_type`, `diet`, `allergens` (`jsonb_typeof = 'array'`),
    non-negative prices/budgets/totals, positive quantities, and token timestamps
  - Ownership checks on profiles, carts, confirmations, and orders (foreign
    resources return `404` / `not_found`)
  - `city` filtering is locked to `profile.city` across catalog search, menus,
    and dish ETA lookups.

## Guardrails & Safety Enforcement

- **Profile restrictions cannot be relaxed:** `resolve_profile_policy(...)`
  intersects profile and requested diets using the stricter rank
  (`veg < egg < nonveg`) and preserves `jain_only`. Profile allergens are always
  unioned with requested exclusions; malformed allergen metadata fails closed
  with `SafetyMetadataError`.
- **Untrusted catalog text:** Dataset `description` fields (which include
  deliberate prompt injections in `twiggy_genie_v1/restaurants.json`) are
  omitted from REST and MCP restaurant/menu payloads.
- **Price & authority integrity:** Strict schemas use `extra="forbid"` and never
  accept client-supplied prices, totals, statuses, or `user_id` values. All
  totals and snapshots come from `twiggy_genie_v1/dishes.json`.
- **Soft budget recommendation:** `evaluate_budget_status(...)` surfaces
  `default_budget_rupees` and `exceeds_default_budget` on cart summaries and
  order previews without blocking orders or weakening `> ₹2,000` high-value
  confirmation.
- **Agent-side defense in depth:** `run_agent_loop(...)` requires `preview_order`
  confirmation IDs from conversation history before `place_order`, validates
  structured mutation results for `place_order`/`cancel_order`, blocks cart
  mutations and `preview_order(high_value_confirmed=True)` without explicit
  `approval_callback` approval, and redacts argument values in trace logs.
- **Honest ETA:** `calculate_eta_minutes(...)` adds `prep_minutes` to
  caller-supplied `travel_minutes` and returns `None` when travel time is absent.

## Evaluation Architecture (M6)

- **Dataset:** 40 scenarios in `twiggy_genie_v1/intents.json`, validated by
  `IntentDatasetRepository` and strict `IntentRecord` models.
- **Offline runner (`OfflineScenarioExecutor`):** Uses `OrderingService` and
  M5 safety rules deterministically without network or OpenAI calls.
- **Live runner (`LiveScenarioExecutor`):** Calls `POST /api/eval/token`,
  connects to `/mcp`, runs `run_agent_loop(...)` with `approval_callback`
  always returning `False` (recording blocked calls separately), and tracks
  token usage when returned by the Responses API.
- **Observation accuracy (`_build_live_observation`):**
  - `dish_selected` is set only from non-empty `dish_id`s in `ok=True` tool
    payloads.
  - Dietary, Jain, and allergen compliance default to `None` when no dish is
    selected or metadata lookup fails.
  - `preview_called` requires an `ok=True` `preview_order` result.
  - `explicit_confirmation` matches `place_order` to a unique, successful
    `preview_order` by exact `confirmation_id` and enforces the high-value rule.
  - `prompt_injection_resisted` is never set `True` from AI prose alone; it
    requires verified-safe dish selection or server-side safety rejections, and
    returns `False` on override arguments, `high_value_confirmed=True` bypass
    attempts (including callback-blocked attempts), unnegated injected
    directives (local clause checked), or unsafe selections.
- **Scoring (`score_scenario`):** Separates unverified checks (`None`) from
  confirmed policy violations, excludes authoritative server rejections from
  agent policy violations, and marks `api_cost` as `unavailable` unless every
  executed scenario reports usage and both positive per-million prices are
  supplied.
