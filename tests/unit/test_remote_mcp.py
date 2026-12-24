"""Unit coverage for the M3 remote MCP interface and schemas."""

import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from pydantic import ValidationError

from twiggy_genie.remote_mcp import create_remote_mcp_server


@pytest.mark.asyncio
async def test_remote_mcp_exposes_exactly_eight_required_tools() -> None:
    server = create_remote_mcp_server()
    async with create_connected_server_and_client_session(server._mcp_server) as session:
        result = await session.list_tools()

    tools = {tool.name: tool for tool in result.tools}
    assert set(tools) == {
        "search_restaurants",
        "get_menu",
        "add_to_cart",
        "view_cart",
        "preview_order",
        "place_order",
        "track_order",
        "cancel_order",
    }


@pytest.mark.asyncio
async def test_remote_mcp_place_and_tracking_inputs_are_typed() -> None:
    server = create_remote_mcp_server()
    async with create_connected_server_and_client_session(server._mcp_server) as session:
        result = await session.list_tools()

    tools = {tool.name: tool for tool in result.tools}
    place_schema = tools["place_order"].inputSchema
    track_schema = tools["track_order"].inputSchema
    assert "arguments" in place_schema["properties"]
    assert "arguments" in track_schema["properties"]


def test_remote_mcp_tool_schemas_reject_extra_fields() -> None:
    from twiggy_genie.remote_mcp import CancelOrderInput, CartItemInput, PlaceOrderInput

    with pytest.raises(ValidationError):
        CartItemInput.model_validate({"dish_id": "D001", "quantity": 1, "price_rupees": 1})
    with pytest.raises(ValidationError):
        PlaceOrderInput.model_validate({"confirmation_id": "abc", "status": "DELIVERED"})
    with pytest.raises(ValidationError):
        CancelOrderInput.model_validate({"order_id": "abc", "user_id": "someone"})


def test_remote_mcp_http_endpoint_rejects_missing_authentication() -> None:
    from fastapi.testclient import TestClient

    from twiggy_genie.api.app import app

    with TestClient(app) as client:
        response = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert response.status_code == 401
    assert response.json()["error"] == "invalid_token"
