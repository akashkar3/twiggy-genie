"""Standalone stdio MCP client for the Twiggy Genie server."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from anyio import EndOfStream
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from mcp.types import Tool
from openai import OpenAI, OpenAIError

from twiggy_genie.agent import (
    AgentIterationLimitError,
    AgentRefusalError,
    AgentResponseError,
    ConversationStore,
    FunctionCallMetadata,
    run_agent_loop,
)
from twiggy_genie.config import (
    ConfigurationError,
    RemoteMCPSettings,
    create_openai_client,
    create_remote_mcp_http_headers,
    get_remote_mcp_settings,
)
from twiggy_genie.tools.openai_adapter import UnsupportedSchemaError, convert_mcp_tools

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _display_result(result: Any) -> None:
    """Display structured tool output when present, otherwise text content."""
    structured_content = getattr(result, "structuredContent", None)
    if structured_content is None:
        structured_content = getattr(result, "structured_content", None)

    if structured_content is not None:
        print(json.dumps(structured_content, ensure_ascii=False, indent=2, default=str))
        return

    text_blocks = [getattr(block, "text", None) for block in result.content]
    displayed_text = [text for text in text_blocks if isinstance(text, str)]
    if displayed_text:
        print("\n".join(displayed_text))
    else:
        print("The MCP tool returned no displayable content.")


async def discover_openai_tools(
    session: ClientSession,
) -> tuple[dict[str, Tool], list[dict[str, Any]]]:
    """Discover all MCP pages and return source tools plus OpenAI definitions."""
    mcp_tools = []
    cursor: str | None = None
    while True:
        page = await session.list_tools(cursor=cursor)
        mcp_tools.extend(page.tools)
        cursor = getattr(page, "nextCursor", None)
        if cursor is None:
            break

    mcp_tools_by_name = {tool.name: tool for tool in mcp_tools}
    openai_tools = convert_mcp_tools(mcp_tools)
    return mcp_tools_by_name, openai_tools


def _server_parameters() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "twiggy_genie"],
        cwd=PROJECT_ROOT,
    )


def _approve_cart_mutation(customer_request: str, function_call: FunctionCallMetadata) -> bool:
    """Ask for explicit approval before dispatching a cart-changing tool."""
    print(f"Customer request: {customer_request}")
    print(
        json.dumps(
            {
                "function_name": function_call.name,
                "call_id": function_call.call_id,
                "arguments": function_call.arguments,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    try:
        if function_call.name == "place_order":
            action = "place this order"
        elif function_call.name == "preview_order":
            action = "confirm this high-value order"
        else:
            action = "make this cart change"
        answer = input(f"Approve {action}? Type 'yes' to approve: ")
    except EOFError:
        return False
    return answer.strip().casefold() == "yes"


async def run_client() -> None:
    """Keep an interactive conversation connected to MCP and OpenAI."""
    try:
        remote_settings = get_remote_mcp_settings()
        if remote_settings is not None:
            await run_remote_client(remote_settings)
            return
        async with (
            stdio_client(_server_parameters()) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()

            mcp_tools_by_name, openai_tools = await discover_openai_tools(session)
            tool_names = [tool["name"] for tool in openai_tools]
            print(
                f"Discovered and converted {len(tool_names)} MCP tools; "
                f"retained {len(mcp_tools_by_name)} MCP definitions: "
                f"{', '.join(tool_names)}"
            )

            openai_client: OpenAI | None = None
            conversation_store = ConversationStore(max_turns=40)
            conversation_id = f"stdio-{uuid4().hex}"
            conversation_history = conversation_store.history(conversation_id)
            while True:
                try:
                    customer_request = input("What would you like help with? ").strip()
                except EOFError:
                    print("Goodbye.")
                    return

                if customer_request.casefold() in {"exit", "quit"}:
                    print("Goodbye.")
                    return
                if not customer_request:
                    print("Please enter a request.")
                    continue

                if openai_client is None:
                    openai_client = create_openai_client()
                final_text = await run_agent_loop(
                    openai_client,
                    session,
                    customer_request,
                    mcp_tools_by_name,
                    openai_tools,
                    approval_callback=_approve_cart_mutation,
                    conversation_history=conversation_history,
                )
                print(final_text)
    except ConfigurationError as exc:
        print(f"OpenAI configuration error: {exc}", file=sys.stderr)
    except AgentIterationLimitError as exc:
        print(f"Twiggy Genie agent stopped: {exc}", file=sys.stderr)
    except AgentRefusalError as exc:
        print(f"Twiggy Genie could not fulfill the request: {exc}", file=sys.stderr)
    except AgentResponseError as exc:
        print(f"Twiggy Genie did not receive a usable answer: {exc}", file=sys.stderr)
    except UnsupportedSchemaError as exc:
        print(
            f"Could not convert an MCP tool schema for OpenAI: {exc}",
            file=sys.stderr,
        )
    except OpenAIError as exc:
        print(
            f"OpenAI request failed ({type(exc).__name__}). Check service status "
            "and client configuration.",
            file=sys.stderr,
        )
    except (EndOfStream, McpError, OSError, TimeoutError) as exc:
        print(
            "Could not connect to or start the Twiggy Genie MCP server "
            f"({type(exc).__name__}): {exc}",
            file=sys.stderr,
        )


async def run_mcp_smoke_test() -> None:
    """Run the earlier read-only MCP find_restaurants smoke test."""
    try:
        async with (
            stdio_client(_server_parameters()) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            result = await session.call_tool(
                "find_restaurants",
                {"city": "Bengaluru"},
            )
            if result.isError:
                print("The find_restaurants MCP tool call failed:", file=sys.stderr)
                _display_result(result)
                return

            print('find_restaurants result for city="Bengaluru":')
            _display_result(result)
    except (EndOfStream, McpError, OSError, TimeoutError) as exc:
        print(
            "Could not connect to or start the Twiggy Genie MCP server "
            f"({type(exc).__name__}): {exc}",
            file=sys.stderr,
        )


async def run_remote_client(settings: RemoteMCPSettings) -> None:
    """Run the interactive agent against the authenticated remote MCP endpoint."""
    http_client = httpx.AsyncClient(
        headers=create_remote_mcp_http_headers(settings),
        timeout=httpx.Timeout(20.0),
    )
    try:
        async with (
            streamable_http_client(settings.server_url, http_client=http_client) as (
                read_stream,
                write_stream,
                _session_id,
            ),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            mcp_tools_by_name, openai_tools = await discover_openai_tools(session)
            openai_client: OpenAI | None = None
            conversation_store = ConversationStore(max_turns=40)
            conversation_id = "remote-" + hashlib.sha256(settings.bearer_token.encode()).hexdigest()
            conversation_history = conversation_store.history(conversation_id)
            while True:
                try:
                    customer_request = input("What would you like help with? ").strip()
                except EOFError:
                    print("Goodbye.")
                    return
                if customer_request.casefold() in {"exit", "quit"}:
                    print("Goodbye.")
                    return
                if not customer_request:
                    print("Please enter a request.")
                    continue
                if openai_client is None:
                    openai_client = create_openai_client()
                final_text = await run_agent_loop(
                    openai_client,
                    session,
                    customer_request,
                    mcp_tools_by_name,
                    openai_tools,
                    approval_callback=_approve_cart_mutation,
                    conversation_history=conversation_history,
                )
                print(final_text)
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code
        if status_code in {401, 403}:
            print(
                "Remote MCP authentication failed. Check the configured bearer token.",
                file=sys.stderr,
            )
        else:
            print(
                f"Remote MCP returned HTTP {status_code}; the request was not completed.",
                file=sys.stderr,
            )
    except httpx.TimeoutException:
        print("Remote MCP request timed out. Please try again.", file=sys.stderr)
    except TimeoutError:
        print("Remote MCP request timed out. Please try again.", file=sys.stderr)
    except httpx.ConnectError:
        print("Could not connect to the configured remote MCP server.", file=sys.stderr)
    except httpx.RequestError:
        print(
            "The remote MCP transport request failed; no tool operation is confirmed.",
            file=sys.stderr,
        )
    except McpError:
        print(
            "Remote MCP authentication or protocol request failed; no tool operation is confirmed.",
            file=sys.stderr,
        )
    except (EndOfStream, OSError):
        print("Remote MCP connection failed; no tool operation is confirmed.", file=sys.stderr)
    finally:
        await http_client.aclose()


def main() -> None:
    """Run the OpenAI request or the earlier MCP-only smoke test."""
    if sys.argv[1:] == ["--mcp-smoke-test"]:
        asyncio.run(run_mcp_smoke_test())
    else:
        asyncio.run(run_client())


if __name__ == "__main__":
    main()
