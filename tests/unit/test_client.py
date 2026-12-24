"""Unit tests for the standalone MCP client without launching a server."""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, Self

import httpx
import pytest
from mcp.shared.exceptions import McpError
from mcp.types import ErrorData, Tool
from openai import OpenAIError

import twiggy_genie.client as client_module

TOOL_NAMES = (
    "find_restaurants",
    "get_menu",
    "check_restaurant_open",
    "calculate_total",
    "calculate_eta",
    "create_cart",
    "get_cart",
    "calculate_cart_total",
    "add_to_cart",
    "update_cart_item",
    "remove_from_cart",
    "clear_cart",
)


def _tool(name: str, schema: dict[str, Any] | None = None) -> Tool:
    return Tool(
        name=name,
        description=f"Description for {name}",
        inputSchema=schema or {"type": "object", "properties": {}, "required": []},
    )


class FakeSession:
    """Small async session fake for client lifecycle tests."""

    def __init__(
        self,
        read_stream: object,
        write_stream: object,
        pages: list[SimpleNamespace] | None = None,
    ) -> None:
        self.read_stream = read_stream
        self.write_stream = write_stream
        self.initialized = False
        self.call: tuple[str, dict[str, object]] | None = None
        self.pages = pages or [
            SimpleNamespace(tools=[_tool(name) for name in TOOL_NAMES], nextCursor=None)
        ]
        self.list_tools_cursors: list[str | None] = []
        self.page_index = 0

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def initialize(self) -> None:
        self.initialized = True

    async def list_tools(self, cursor: str | None = None) -> SimpleNamespace:
        self.list_tools_cursors.append(cursor)
        page = self.pages[self.page_index]
        self.page_index += 1
        return page

    async def call_tool(self, name: str, arguments: dict[str, object]) -> Any:
        self.call = (name, arguments)
        return SimpleNamespace(
            isError=False,
            structuredContent={"ok": True, "count": 1},
            content=[],
        )


@pytest.mark.asyncio
async def test_client_launches_server_discovers_tools_and_calls_search(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured_parameters: list[object] = []
    fake_session: FakeSession | None = None
    responses_requests: list[dict[str, Any]] = []

    class FakeResponses:
        def create(self, **kwargs: Any) -> SimpleNamespace:
            responses_requests.append(kwargs)
            return SimpleNamespace(output=[], output_text="Here are some restaurants.")

    fake_openai_client = SimpleNamespace(responses=FakeResponses())

    @asynccontextmanager
    async def fake_stdio(parameters: object):
        captured_parameters.append(parameters)
        yield "read", "write"

    def fake_session_factory(read_stream: object, write_stream: object) -> FakeSession:
        nonlocal fake_session
        fake_session = FakeSession(read_stream, write_stream)
        return fake_session

    monkeypatch.setattr(client_module, "stdio_client", fake_stdio)
    monkeypatch.setattr(client_module, "ClientSession", fake_session_factory)
    monkeypatch.setattr(client_module, "create_openai_client", lambda: fake_openai_client)
    customer_inputs = iter(["Find vegetarian restaurants in Bengaluru.", "exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(customer_inputs))

    await client_module.run_client()

    parameters = captured_parameters[0]
    assert parameters.command == client_module.sys.executable
    assert parameters.args == ["-m", "twiggy_genie"]
    assert parameters.cwd == client_module.PROJECT_ROOT
    assert fake_session is not None and fake_session.initialized
    assert fake_session.call is None
    assert len(responses_requests) == 1
    assert responses_requests[0]["model"] == "gpt-4o-mini"
    assert responses_requests[0]["input"] == [
        {"role": "user", "content": "Find vegetarian restaurants in Bengaluru."}
    ]
    assert [tool["name"] for tool in responses_requests[0]["tools"]] == list(TOOL_NAMES)
    output = capsys.readouterr().out
    assert "Discovered and converted 12 MCP tools" in output
    assert "clear_cart" in output
    assert "Here are some restaurants." in output


@pytest.mark.asyncio
async def test_discovery_converts_all_twelve_tools() -> None:
    session = FakeSession("read", "write")

    mcp_tools_by_name, converted = await client_module.discover_openai_tools(session)

    assert [tool["name"] for tool in converted] == list(TOOL_NAMES)
    assert all(tool["type"] == "function" and tool["strict"] is True for tool in converted)
    assert session.list_tools_cursors == [None]
    assert set(mcp_tools_by_name) == set(TOOL_NAMES)
    assert all(
        mcp_tools_by_name[name] is session.pages[0].tools[index]
        for index, name in enumerate(TOOL_NAMES)
    )


@pytest.mark.asyncio
async def test_discovery_includes_new_tools_without_name_changes() -> None:
    new_tool = _tool("future_dietary_search")
    session = FakeSession(
        "read",
        "write",
        [SimpleNamespace(tools=[new_tool], nextCursor=None)],
    )

    mcp_tools_by_name, converted = await client_module.discover_openai_tools(session)

    assert [tool["name"] for tool in converted] == ["future_dietary_search"]
    assert mcp_tools_by_name["future_dietary_search"] is new_tool


@pytest.mark.asyncio
async def test_discovery_follows_mcp_tool_pagination() -> None:
    session = FakeSession(
        "read",
        "write",
        [
            SimpleNamespace(tools=[_tool("first_page_tool")], nextCursor="page-2"),
            SimpleNamespace(tools=[_tool("second_page_tool")], nextCursor=None),
        ],
    )

    mcp_tools_by_name, converted = await client_module.discover_openai_tools(session)

    assert [tool["name"] for tool in converted] == [
        "first_page_tool",
        "second_page_tool",
    ]
    assert session.list_tools_cursors == [None, "page-2"]
    assert set(mcp_tools_by_name) == {"first_page_tool", "second_page_tool"}


@pytest.mark.asyncio
async def test_client_reports_unsupported_tool_schema(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_tool = _tool(
        "unsupported_tool",
        {
            "type": "object",
            "properties": {"value": {"type": "string", "patternProperties": {}}},
            "required": ["value"],
        },
    )
    fake_session: FakeSession | None = None

    @asynccontextmanager
    async def fake_stdio(_parameters: object):
        yield "read", "write"

    def fake_session_factory(read_stream: object, write_stream: object) -> FakeSession:
        nonlocal fake_session
        fake_session = FakeSession(
            read_stream,
            write_stream,
            [SimpleNamespace(tools=[bad_tool], nextCursor=None)],
        )
        return fake_session

    monkeypatch.setattr(client_module, "stdio_client", fake_stdio)
    monkeypatch.setattr(client_module, "ClientSession", fake_session_factory)

    await client_module.run_client()

    error_output = capsys.readouterr().err
    assert "Could not convert an MCP tool schema for OpenAI" in error_output
    assert "patternProperties" in error_output
    assert fake_session is not None and fake_session.call is None


def test_client_displays_text_when_structured_content_is_unavailable(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = SimpleNamespace(
        structuredContent=None,
        content=[SimpleNamespace(text='{"ok": true}')],
    )

    client_module._display_result(result)

    assert '{"ok": true}' in capsys.readouterr().out


@pytest.mark.asyncio
async def test_client_reports_server_startup_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    @asynccontextmanager
    async def failed_stdio(_parameters: object):
        raise OSError("process could not start")
        yield  # pragma: no cover

    monkeypatch.setattr(client_module, "stdio_client", failed_stdio)

    await client_module.run_client()

    error_output = capsys.readouterr().err
    assert "Could not connect to or start the Twiggy Genie MCP server" in error_output
    assert "process could not start" in error_output


@pytest.mark.asyncio
async def test_client_reports_openai_error_without_exposing_error_details(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    @asynccontextmanager
    async def fake_stdio(_parameters: object):
        yield "read", "write"

    async def failed_agent_loop(*_args: object, **_kwargs: object) -> str:
        raise OpenAIError("sensitive request and credential details")

    monkeypatch.setattr(client_module, "stdio_client", fake_stdio)
    monkeypatch.setattr(
        client_module,
        "ClientSession",
        lambda read_stream, write_stream: FakeSession(read_stream, write_stream),
    )
    monkeypatch.setattr(client_module, "create_openai_client", lambda: SimpleNamespace())
    monkeypatch.setattr(client_module, "run_agent_loop", failed_agent_loop)
    monkeypatch.setattr("builtins.input", lambda _prompt: "Find restaurants in Bengaluru.")

    await client_module.run_client()

    error_output = capsys.readouterr().err
    assert "OpenAI request failed (OpenAIError)" in error_output
    assert "sensitive request and credential details" not in error_output


@pytest.mark.asyncio
async def test_empty_input_then_valid_turn_shares_history_and_reuses_openai(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    @asynccontextmanager
    async def fake_stdio(_parameters: object):
        yield "read", "write"

    calls: list[str] = []
    histories: list[list[Any]] = []
    requests: list[str] = []
    openai_clients: list[SimpleNamespace] = []
    clients_seen: list[object] = []

    def unexpected_openai_client() -> SimpleNamespace:
        calls.append("create_openai_client")
        client = SimpleNamespace(name="fake-openai")
        openai_clients.append(client)
        return client

    async def fake_agent_loop(
        client: object,
        _session: object,
        customer_request: str,
        _mcp_tools: object,
        _openai_tools: object,
        *,
        approval_callback: object,
        conversation_history: list[Any],
    ) -> str:
        calls.append("run_agent_loop")
        clients_seen.append(client)
        requests.append(customer_request)
        histories.append(conversation_history)
        conversation_history.append({"role": "user", "content": customer_request})
        conversation_history.append({"role": "assistant", "content": "Answer."})
        assert approval_callback is client_module._approve_cart_mutation
        return "Answer."

    monkeypatch.setattr(client_module, "stdio_client", fake_stdio)
    monkeypatch.setattr(
        client_module,
        "ClientSession",
        lambda read_stream, write_stream: FakeSession(read_stream, write_stream),
    )
    monkeypatch.setattr(client_module, "create_openai_client", unexpected_openai_client)
    monkeypatch.setattr(client_module, "run_agent_loop", fake_agent_loop)
    customer_inputs = iter(["", "Find restaurants in Chennai.", "Show the menu.", "qUiT"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(customer_inputs))

    await client_module.run_client()

    assert calls == ["create_openai_client", "run_agent_loop", "run_agent_loop"]
    assert requests == ["Find restaurants in Chennai.", "Show the menu."]
    assert len(openai_clients) == 1
    assert clients_seen == [openai_clients[0], openai_clients[0]]
    assert len(histories) == 2 and histories[0] is histories[1]
    assert histories[0] == [
        {"role": "user", "content": "Find restaurants in Chennai."},
        {"role": "assistant", "content": "Answer."},
        {"role": "user", "content": "Show the menu."},
        {"role": "assistant", "content": "Answer."},
    ]
    assert "Please enter a request." in capsys.readouterr().out


@pytest.mark.parametrize("command", ["ExIt", "QuIt"])
@pytest.mark.asyncio
async def test_exit_and_quit_commands_do_not_create_openai_client(
    command: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    @asynccontextmanager
    async def fake_stdio(_parameters: object):
        yield "read", "write"

    openai_client_calls: list[str] = []
    agent_calls: list[str] = []
    monkeypatch.setattr(client_module, "stdio_client", fake_stdio)
    monkeypatch.setattr(
        client_module,
        "ClientSession",
        lambda read_stream, write_stream: FakeSession(read_stream, write_stream),
    )
    monkeypatch.setattr(
        client_module,
        "create_openai_client",
        lambda: openai_client_calls.append("called"),
    )

    async def unexpected_agent(*_args: object, **_kwargs: object) -> str:
        agent_calls.append("called")
        return "unexpected"

    monkeypatch.setattr(client_module, "run_agent_loop", unexpected_agent)
    monkeypatch.setattr("builtins.input", lambda _prompt: command)

    await client_module.run_client()

    assert openai_client_calls == []
    assert agent_calls == []
    assert "Goodbye." in capsys.readouterr().out


@pytest.mark.asyncio
async def test_eof_exits_client_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    @asynccontextmanager
    async def fake_stdio(_parameters: object):
        yield "read", "write"

    monkeypatch.setattr(client_module, "stdio_client", fake_stdio)
    monkeypatch.setattr(
        client_module,
        "ClientSession",
        lambda read_stream, write_stream: FakeSession(read_stream, write_stream),
    )

    def input_eof(_prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", input_eof)

    await client_module.run_client()

    assert "Goodbye." in capsys.readouterr().out


@pytest.mark.asyncio
async def test_mcp_smoke_test_still_calls_find_restaurants(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    @asynccontextmanager
    async def fake_stdio(_parameters: object):
        yield "read", "write"

    fake_session: FakeSession | None = None

    def session_factory(read_stream: object, write_stream: object) -> FakeSession:
        nonlocal fake_session
        fake_session = FakeSession(read_stream, write_stream)
        return fake_session

    monkeypatch.setattr(client_module, "stdio_client", fake_stdio)
    monkeypatch.setattr(client_module, "ClientSession", session_factory)

    await client_module.run_mcp_smoke_test()

    assert fake_session is not None
    assert fake_session.call == ("find_restaurants", {"city": "Bengaluru"})
    assert 'find_restaurants result for city="Bengaluru"' in capsys.readouterr().out


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (
            httpx.HTTPStatusError(
                "unauthorized",
                request=httpx.Request("POST", "https://mcp.example.test/mcp"),
                response=httpx.Response(
                    401, request=httpx.Request("POST", "https://mcp.example.test/mcp")
                ),
            ),
            "authentication failed",
        ),
        (
            httpx.HTTPStatusError(
                "forbidden",
                request=httpx.Request("POST", "https://mcp.example.test/mcp"),
                response=httpx.Response(
                    403, request=httpx.Request("POST", "https://mcp.example.test/mcp")
                ),
            ),
            "authentication failed",
        ),
        (
            httpx.RequestError(
                "generic request failure containing super-secret-token",
                request=httpx.Request("POST", "https://mcp.example.test/mcp"),
            ),
            "transport request failed",
        ),
        (
            TimeoutError("timeout containing super-secret-token"),
            "timed out",
        ),
        (
            McpError(ErrorData(code=-32603, message="MCP failed containing super-secret-token")),
            "protocol request failed",
        ),
    ],
)
async def test_remote_mcp_transport_errors_are_safe(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: Exception,
    expected: str,
) -> None:
    @asynccontextmanager
    async def failing_stream(_url: str, http_client: object):
        raise failure
        yield "read", "write", None

    monkeypatch.setattr(client_module, "streamable_http_client", failing_stream)
    settings = client_module.RemoteMCPSettings(
        server_url="https://mcp.example.test/mcp",
        bearer_token="super-secret-token",
    )

    await client_module.run_remote_client(settings)

    error = capsys.readouterr().err
    assert expected.lower() in error.lower()
    assert "super-secret-token" not in error


@pytest.mark.asyncio
async def test_two_remote_invocations_with_same_bearer_have_independent_stores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_instances: list[object] = []

    class CapturingStore:
        def __init__(self, max_turns: int = 40) -> None:
            self.max_turns = max_turns
            self.histories: dict[str, list[Any]] = {}
            store_instances.append(self)

        def history(self, conversation_id: str) -> list[Any]:
            return self.histories.setdefault(conversation_id, [])

    @asynccontextmanager
    async def fake_stream(_url: str, http_client: object):
        yield "read", "write", "session-id-not-for-logging"

    monkeypatch.setattr(client_module, "ConversationStore", CapturingStore)
    monkeypatch.setattr(client_module, "streamable_http_client", fake_stream)
    monkeypatch.setattr(
        client_module,
        "ClientSession",
        lambda read_stream, write_stream: FakeSession(read_stream, write_stream),
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: "exit")
    settings = client_module.RemoteMCPSettings(
        server_url="https://mcp.example.test/mcp",
        bearer_token="same-bearer-token",
    )

    await client_module.run_remote_client(settings)
    await client_module.run_remote_client(settings)

    assert len(store_instances) == 2
    first = store_instances[0]
    second = store_instances[1]
    assert first is not second
    assert first.histories is not second.histories
    assert set(first.histories) == set(second.histories)


@pytest.mark.asyncio
async def test_stdio_and_remote_histories_are_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    store_instances: list[tuple[str, dict[str, list[Any]]]] = []

    class CapturingStore:
        def __init__(self, max_turns: int = 40) -> None:
            self.max_turns = max_turns
            self.histories: dict[str, list[Any]] = {}
            store_instances.append(("store", self.histories))

        def history(self, conversation_id: str) -> list[Any]:
            return self.histories.setdefault(conversation_id, [])

    @asynccontextmanager
    async def fake_stdio(_parameters: object):
        yield "read", "write"

    @asynccontextmanager
    async def fake_stream(_url: str, http_client: object):
        yield "read", "write", "remote-session-id"

    monkeypatch.setattr(client_module, "ConversationStore", CapturingStore)
    monkeypatch.setattr(client_module, "get_remote_mcp_settings", lambda: None)
    monkeypatch.setattr(client_module, "stdio_client", fake_stdio)
    monkeypatch.setattr(client_module, "streamable_http_client", fake_stream)
    monkeypatch.setattr(
        client_module,
        "ClientSession",
        lambda read_stream, write_stream: FakeSession(read_stream, write_stream),
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: "exit")

    await client_module.run_client()

    monkeypatch.setattr(
        client_module,
        "get_remote_mcp_settings",
        lambda: client_module.RemoteMCPSettings(
            server_url="https://mcp.example.test/mcp",
            bearer_token="isolation-token",
        ),
    )
    await client_module.run_remote_client(
        client_module.RemoteMCPSettings(
            server_url="https://mcp.example.test/mcp",
            bearer_token="isolation-token",
        )
    )

    assert len(store_instances) == 2
    stdio_histories = store_instances[0][1]
    remote_histories = store_instances[1][1]
    assert stdio_histories is not remote_histories
    stdio_ids = set(stdio_histories)
    remote_ids = set(remote_histories)
    assert all(conversation_id.startswith("stdio-") for conversation_id in stdio_ids)
    assert all(conversation_id.startswith("remote-") for conversation_id in remote_ids)


@pytest.mark.asyncio
async def test_remote_logs_do_not_leak_bearer_or_session_identifier(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    @asynccontextmanager
    async def fake_stream(_url: str, http_client: object):
        yield "read", "write", "session-private-identifier"

    monkeypatch.setattr(client_module, "streamable_http_client", fake_stream)
    monkeypatch.setattr(
        client_module,
        "ClientSession",
        lambda read_stream, write_stream: FakeSession(read_stream, write_stream),
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: "exit")
    settings = client_module.RemoteMCPSettings(
        server_url="https://mcp.example.test/mcp",
        bearer_token="bearer-private-token",
    )

    await client_module.run_remote_client(settings)

    captured = capsys.readouterr()
    assert "bearer-private-token" not in captured.out
    assert "bearer-private-token" not in captured.err
    assert "session-private-identifier" not in captured.out
    assert "session-private-identifier" not in captured.err
