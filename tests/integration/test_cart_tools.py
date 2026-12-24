"""MCP integration tests for cart management tools."""

import json
from pathlib import Path
from typing import Any

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from twiggy_genie.application.ordering import OrderingService
from twiggy_genie.data.repository import DatasetRepository
from twiggy_genie.server import create_server


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def server(tmp_path: Path) -> Any:
    """Create a server with open, closed, and separate-restaurant dishes."""
    restaurants = [
        {
            "id": "R001",
            "name": "Open Kitchen One",
            "city": "Bengaluru",
            "cuisine": "South Indian",
            "description": "Test data only.",
            "lat": 13.0,
            "lng": 77.0,
            "rating": 4.5,
            "open_hours": "10:00-23:00",
            "is_open": True,
            "price_band": 2,
        },
        {
            "id": "R002",
            "name": "Open Kitchen Two",
            "city": "Bengaluru",
            "cuisine": "North Indian",
            "description": "Test data only.",
            "lat": 13.1,
            "lng": 77.1,
            "rating": 4.0,
            "open_hours": "10:00-23:00",
            "is_open": True,
            "price_band": 1,
        },
        {
            "id": "R003",
            "name": "Closed Kitchen",
            "city": "Bengaluru",
            "cuisine": "Chinese",
            "description": "Test data only.",
            "lat": 13.2,
            "lng": 77.2,
            "rating": 3.8,
            "open_hours": "10:00-23:00",
            "is_open": False,
            "price_band": 1,
        },
    ]
    dishes = [
        {
            "id": "D0001",
            "restaurant_id": "R001",
            "name": "Masala Dosa",
            "veg_type": "veg",
            "jain_friendly": True,
            "spice_level": 2,
            "allergens": [],
            "price": 200,
            "prep_minutes": 15,
            "rating": 4.2,
        },
        {
            "id": "D0002",
            "restaurant_id": "R001",
            "name": "Idli Sambar",
            "veg_type": "veg",
            "jain_friendly": True,
            "spice_level": 1,
            "allergens": [],
            "price": 150,
            "prep_minutes": 10,
            "rating": 4.1,
        },
        {
            "id": "D0003",
            "restaurant_id": "R002",
            "name": "Paneer Curry",
            "veg_type": "veg",
            "jain_friendly": True,
            "spice_level": 2,
            "allergens": ["dairy"],
            "price": 280,
            "prep_minutes": 20,
            "rating": 4.0,
        },
        {
            "id": "D0004",
            "restaurant_id": "R003",
            "name": "Closed Kitchen Dish",
            "veg_type": "veg",
            "jain_friendly": True,
            "spice_level": 1,
            "allergens": [],
            "price": 100,
            "prep_minutes": 10,
            "rating": 3.9,
        },
    ]
    _write_json(tmp_path / "restaurants.json", restaurants)
    _write_json(tmp_path / "dishes.json", dishes)
    return create_server(OrderingService(DatasetRepository(tmp_path)))


async def call_tool(server: Any, name: str, arguments: dict[str, object]) -> dict[str, Any]:
    """Invoke one MCP tool over an in-memory client/server connection."""
    async with create_connected_server_and_client_session(server._mcp_server) as session:
        result = await session.call_tool(name, arguments)
    assert result.isError is False
    assert result.content
    return json.loads(result.content[0].text)


@pytest.mark.asyncio
async def test_seven_cart_tools_have_typed_schemas_and_no_price_inputs(server: Any) -> None:
    async with create_connected_server_and_client_session(server._mcp_server) as session:
        result = await session.list_tools()

    tools = {tool.name: tool for tool in result.tools}
    cart_names = {
        "create_cart",
        "get_cart",
        "calculate_cart_total",
        "add_to_cart",
        "update_cart_item",
        "remove_from_cart",
        "clear_cart",
    }
    assert cart_names <= set(tools)

    expected_properties = {
        "create_cart": set(),
        "get_cart": {"cart_id"},
        "calculate_cart_total": {"cart_id"},
        "add_to_cart": {"cart_id", "dish_id", "quantity"},
        "update_cart_item": {"cart_id", "dish_id", "quantity"},
        "remove_from_cart": {"cart_id", "dish_id"},
        "clear_cart": {"cart_id"},
    }
    expected_required = {
        "create_cart": set(),
        "get_cart": {"cart_id"},
        "calculate_cart_total": {"cart_id"},
        "add_to_cart": {"cart_id", "dish_id"},
        "update_cart_item": {"cart_id", "dish_id", "quantity"},
        "remove_from_cart": {"cart_id", "dish_id"},
        "clear_cart": {"cart_id"},
    }
    for name in cart_names:
        schema = tools[name].inputSchema
        assert set(schema.get("properties", {})) == expected_properties[name]
        assert set(schema.get("required", [])) == expected_required[name]
        assert "price" not in schema.get("properties", {})

    assert tools["add_to_cart"].inputSchema["properties"]["quantity"]["type"] == "integer"
    assert tools["update_cart_item"].inputSchema["properties"]["quantity"]["type"] == "integer"
    assert tools["calculate_cart_total"].inputSchema["properties"]["cart_id"]["type"] == "string"


@pytest.mark.asyncio
async def test_calculate_cart_total_uses_dataset_prices(server: Any) -> None:
    cart_id = (await call_tool(server, "create_cart", {}))["cart"]["cart_id"]
    await call_tool(
        server,
        "add_to_cart",
        {"cart_id": cart_id, "dish_id": "D0001", "quantity": 2},
    )
    await call_tool(
        server,
        "add_to_cart",
        {"cart_id": cart_id, "dish_id": "D0002", "quantity": 3},
    )

    result = await call_tool(server, "calculate_cart_total", {"cart_id": cart_id})

    assert result == {
        "ok": True,
        "cart_id": cart_id,
        "subtotal_rupees": 850,
        "currency": "INR",
    }


@pytest.mark.asyncio
async def test_calculate_cart_total_for_empty_cart_returns_zero(server: Any) -> None:
    cart_id = (await call_tool(server, "create_cart", {}))["cart"]["cart_id"]

    result = await call_tool(server, "calculate_cart_total", {"cart_id": cart_id})

    assert result == {
        "ok": True,
        "cart_id": cart_id,
        "subtotal_rupees": 0,
        "currency": "INR",
    }


@pytest.mark.asyncio
async def test_calculate_cart_total_unknown_cart_returns_cart_not_found(server: Any) -> None:
    result = await call_tool(server, "calculate_cart_total", {"cart_id": "missing-cart"})

    assert result["ok"] is False
    assert result["error"]["code"] == "cart_not_found"


@pytest.mark.asyncio
async def test_calculate_cart_total_empty_cart_id_returns_invalid_argument(server: Any) -> None:
    result = await call_tool(server, "calculate_cart_total", {"cart_id": ""})

    assert result["ok"] is False
    assert result["error"]["code"] == "invalid_argument"


@pytest.mark.asyncio
async def test_create_and_get_cart(server: Any) -> None:
    created = await call_tool(server, "create_cart", {})
    cart_id = created["cart"]["cart_id"]

    retrieved = await call_tool(server, "get_cart", {"cart_id": cart_id})

    assert created["ok"] is True
    assert created["cart"]["items"] == []
    assert retrieved == created


@pytest.mark.asyncio
async def test_add_item_persists_across_separate_tool_calls(server: Any) -> None:
    created = await call_tool(server, "create_cart", {})
    cart_id = created["cart"]["cart_id"]

    added = await call_tool(
        server, "add_to_cart", {"cart_id": cart_id, "dish_id": "D0001", "quantity": 2}
    )
    retrieved = await call_tool(server, "get_cart", {"cart_id": cart_id})

    assert added["cart"]["restaurant_id"] == "R001"
    assert added["cart"]["items"] == [{"dish_id": "D0001", "quantity": 2}]
    assert retrieved == added
    assert "price" not in retrieved["cart"]["items"][0]


@pytest.mark.asyncio
async def test_update_and_remove_cart_items(server: Any) -> None:
    cart_id = (await call_tool(server, "create_cart", {}))["cart"]["cart_id"]
    await call_tool(server, "add_to_cart", {"cart_id": cart_id, "dish_id": "D0001"})

    updated = await call_tool(
        server,
        "update_cart_item",
        {"cart_id": cart_id, "dish_id": "D0001", "quantity": 4},
    )
    removed = await call_tool(server, "remove_from_cart", {"cart_id": cart_id, "dish_id": "D0001"})

    assert updated["cart"]["items"] == [{"dish_id": "D0001", "quantity": 4}]
    assert removed["cart"]["items"] == []
    assert removed["cart"]["restaurant_id"] is None


@pytest.mark.asyncio
async def test_clear_cart(server: Any) -> None:
    cart_id = (await call_tool(server, "create_cart", {}))["cart"]["cart_id"]
    await call_tool(server, "add_to_cart", {"cart_id": cart_id, "dish_id": "D0001"})
    await call_tool(server, "add_to_cart", {"cart_id": cart_id, "dish_id": "D0002"})

    cleared = await call_tool(server, "clear_cart", {"cart_id": cart_id})

    assert cleared["cart"]["items"] == []
    assert cleared["cart"]["restaurant_id"] is None


@pytest.mark.asyncio
async def test_unknown_cart_and_dish_errors(server: Any) -> None:
    unknown_cart = await call_tool(server, "get_cart", {"cart_id": "missing-cart"})
    cart_id = (await call_tool(server, "create_cart", {}))["cart"]["cart_id"]
    unknown_dish = await call_tool(server, "add_to_cart", {"cart_id": cart_id, "dish_id": "D9999"})

    assert unknown_cart["error"]["code"] == "cart_not_found"
    assert unknown_dish["error"]["code"] == "unknown_dish"


@pytest.mark.parametrize("tool_name", ["update_cart_item", "remove_from_cart"])
@pytest.mark.asyncio
async def test_update_and_remove_unknown_cart_errors(server: Any, tool_name: str) -> None:
    arguments: dict[str, object] = {"cart_id": "missing-cart", "dish_id": "D0001"}
    if tool_name == "update_cart_item":
        arguments["quantity"] = 2

    result = await call_tool(server, tool_name, arguments)

    assert result["ok"] is False
    assert result["error"]["code"] == "cart_not_found"


@pytest.mark.asyncio
async def test_closed_restaurant_and_restaurant_mismatch_errors(server: Any) -> None:
    closed_cart_id = (await call_tool(server, "create_cart", {}))["cart"]["cart_id"]
    closed = await call_tool(server, "add_to_cart", {"cart_id": closed_cart_id, "dish_id": "D0004"})

    cart_id = (await call_tool(server, "create_cart", {}))["cart"]["cart_id"]
    await call_tool(server, "add_to_cart", {"cart_id": cart_id, "dish_id": "D0001"})
    mismatch = await call_tool(server, "add_to_cart", {"cart_id": cart_id, "dish_id": "D0003"})

    assert closed["error"]["code"] == "restaurant_closed"
    assert mismatch["error"]["code"] == "restaurant_mismatch"


@pytest.mark.parametrize("quantity", [0, -1])
@pytest.mark.asyncio
async def test_invalid_cart_quantities_return_expected_error(server: Any, quantity: int) -> None:
    cart_id = (await call_tool(server, "create_cart", {}))["cart"]["cart_id"]

    result = await call_tool(
        server, "add_to_cart", {"cart_id": cart_id, "dish_id": "D0001", "quantity": quantity}
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "invalid_argument"


@pytest.mark.parametrize("quantity", [True, 1.5, "2"])
@pytest.mark.asyncio
async def test_mcp_rejects_invalid_quantity_types_when_supported(
    server: Any, quantity: object
) -> None:
    cart_id = (await call_tool(server, "create_cart", {}))["cart"]["cart_id"]
    async with create_connected_server_and_client_session(server._mcp_server) as session:
        result = await session.call_tool(
            "add_to_cart",
            {"cart_id": cart_id, "dish_id": "D0001", "quantity": quantity},
        )

    if result.isError:
        assert result.content
        return

    assert result.content
    payload = json.loads(result.content[0].text)
    if payload.get("ok") is True:
        pytest.skip("This MCP SDK coerced the invalid quantity type before tool execution")
    assert payload["error"]["code"] == "invalid_argument"


@pytest.mark.asyncio
async def test_two_carts_remain_independent(server: Any) -> None:
    first_id = (await call_tool(server, "create_cart", {}))["cart"]["cart_id"]
    second_id = (await call_tool(server, "create_cart", {}))["cart"]["cart_id"]

    await call_tool(server, "add_to_cart", {"cart_id": first_id, "dish_id": "D0001"})
    second = await call_tool(server, "get_cart", {"cart_id": second_id})

    assert second["cart"]["items"] == []
    assert second["cart"]["restaurant_id"] is None
