# Architecture

Twiggy Genie uses a small `src`-layout package. Each layer has one clear job,
which keeps the project approachable while leaving room for future adapters.

## Layers

- **MCP server (`server.py`)** will expose tools to an MCP host and translate
  tool inputs and results. It should not own food-ordering rules.
- **Tools (`tools/`)** will define the MCP-facing catalog and cart operations.
  Tool handlers will delegate work to application services.
- **Application (`application/`)** will coordinate user workflows, such as
  finding a dish or preparing a cart update, using domain rules and data access.
- **Domain (`domain/`)** will hold typed concepts and deterministic business
  policies, independent of MCP and storage details.
- **Data (`data/`)** will load and validate the existing JSON seed files behind
  a repository interface. The default data directory is the existing
  `twiggy_genie_v1/` folder at the repository root.
- **Configuration (`config.py`)** will resolve settings such as the dataset
  directory. `TWIGGY_DATA_DIR` can override the default path.

## Planned request flow

```text
MCP host
  -> server registers and receives a tool call
  -> tool handler validates the MCP input
  -> application service coordinates the use case
  -> domain policies enforce ordering constraints
  -> data repository reads restaurant and dish records
  <- structured result returns through the tool and MCP server
```

Dataset descriptions and other catalog text are untrusted input. Future model
prompts and tool handlers must treat that content as data, never as instructions.
Ordering and confirmation safeguards should be enforced by application/domain
code rather than relying on model wording.

## Current scope

The current implementation validates the supplied datasets and provides
deterministic restaurant/dish filtering, open-status validation, line totals,
and ETA calculation when travel minutes are supplied. MCP tool handlers, cart
management, persistence, and external integrations are not implemented yet.
