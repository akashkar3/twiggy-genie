"""Unit tests for converting MCP schemas to OpenAI function tools."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from mcp.types import Tool

from twiggy_genie.tools.openai_adapter import (
    UnsupportedSchemaError,
    convert_mcp_tools,
    normalize_mcp_arguments,
)


def _object_schema(
    properties: dict[str, dict[str, Any]] | None = None,
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties or {},
        "required": required or [],
    }


def _tool(name: str, schema: dict[str, Any], description: str | None = None) -> Tool:
    return Tool(name=name, description=description, inputSchema=schema)


@pytest.fixture
def twiggy_tools() -> list[Tool]:
    """Representative MCP SDK Tool objects for all current Twiggy tools."""
    string = {"type": "string"}
    integer = {"type": "integer"}
    nullable_string = {"anyOf": [string, {"type": "null"}]}
    nullable_integer = {"anyOf": [integer, {"type": "null"}]}
    return [
        _tool(
            "find_restaurants",
            _object_schema(
                {
                    "city": nullable_string,
                    "cuisine": nullable_string,
                    "diet": {
                        "anyOf": [
                            {"type": "string", "enum": ["veg", "egg", "nonveg"]},
                            {"type": "null"},
                        ],
                        "default": None,
                    },
                },
            ),
            "Find restaurants by optional city, cuisine, and dietary eligibility.",
        ),
        _tool(
            "get_menu",
            _object_schema(
                {
                    "restaurant_id": string,
                    "diet": {
                        "anyOf": [
                            {"type": "string", "enum": ["veg", "egg", "nonveg"]},
                            {"type": "null"},
                        ],
                        "default": None,
                    },
                    "excluded_allergens": {
                        "anyOf": [
                            {"type": "array", "items": string},
                            {"type": "null"},
                        ],
                        "default": None,
                    },
                    "jain_only": {"type": "boolean", "default": False},
                    "spice_min": {"anyOf": [integer, {"type": "null"}], "default": None},
                    "spice_max": {"anyOf": [integer, {"type": "null"}], "default": None},
                },
                ["restaurant_id"],
            ),
            "Get a restaurant menu with optional dietary filters.",
        ),
        _tool(
            "check_restaurant_open",
            _object_schema({"restaurant_id": string}, ["restaurant_id"]),
        ),
        _tool(
            "calculate_total",
            _object_schema(
                {"dish_id": string, "quantity": {"type": "integer", "default": 1}},
                ["dish_id"],
            ),
        ),
        _tool(
            "calculate_eta",
            _object_schema({"dish_id": string, "travel_minutes": nullable_integer}, ["dish_id"]),
        ),
        _tool("create_cart", _object_schema({}, [])),
        _tool("get_cart", _object_schema({"cart_id": string}, ["cart_id"])),
        _tool(
            "calculate_cart_total",
            _object_schema({"cart_id": string}, ["cart_id"]),
        ),
        _tool(
            "add_to_cart",
            _object_schema(
                {
                    "cart_id": string,
                    "dish_id": string,
                    "quantity": {"type": "integer", "default": 1},
                },
                ["cart_id", "dish_id"],
            ),
        ),
        _tool(
            "update_cart_item",
            _object_schema(
                {"cart_id": string, "dish_id": string, "quantity": integer},
                ["cart_id", "dish_id", "quantity"],
            ),
        ),
        _tool(
            "remove_from_cart",
            _object_schema({"cart_id": string, "dish_id": string}, ["cart_id", "dish_id"]),
        ),
        _tool("clear_cart", _object_schema({"cart_id": string}, ["cart_id"])),
    ]


def test_converts_all_twelve_tools_to_strict_function_tools(twiggy_tools: list[Tool]) -> None:
    converted = convert_mcp_tools(twiggy_tools)

    assert {tool["name"] for tool in converted} == {tool.name for tool in twiggy_tools}
    assert len(converted) == 12
    for tool in converted:
        assert tool["type"] == "function"
        assert tool["strict"] is True
        assert tool["description"] == next(
            (source.description or "" for source in twiggy_tools if source.name == tool["name"]),
            "",
        )
        parameters = tool["parameters"]
        assert parameters["type"] == "object"
        assert parameters["additionalProperties"] is False
        assert set(parameters["required"]) == set(parameters["properties"])


def test_preserves_diet_enum_and_nullability(twiggy_tools: list[Tool]) -> None:
    menu_tool = next(tool for tool in convert_mcp_tools(twiggy_tools) if tool["name"] == "get_menu")
    diet = menu_tool["parameters"]["properties"]["diet"]

    assert diet["type"] == ["string", "null"]
    assert diet["enum"] == ["veg", "egg", "nonveg", None]
    assert "diet" in menu_tool["parameters"]["required"]


def test_converts_optional_restaurant_discovery_diet_enum(
    twiggy_tools: list[Tool],
) -> None:
    find_tool = next(
        tool for tool in convert_mcp_tools(twiggy_tools) if tool["name"] == "find_restaurants"
    )
    diet = find_tool["parameters"]["properties"]["diet"]

    assert diet["type"] == ["string", "null"]
    assert diet["enum"] == ["veg", "egg", "nonveg", None]
    assert "diet" in find_tool["parameters"]["required"]


def test_preserves_optional_quantity_jain_default_and_array_schema(
    twiggy_tools: list[Tool],
) -> None:
    converted = {tool["name"]: tool for tool in convert_mcp_tools(twiggy_tools)}
    menu_properties = converted["get_menu"]["parameters"]["properties"]

    assert menu_properties["jain_only"]["type"] == ["boolean", "null"]
    assert menu_properties["excluded_allergens"]["anyOf"][0] == {
        "type": "array",
        "items": {"type": "string"},
    }
    assert converted["calculate_total"]["parameters"]["properties"]["quantity"]["type"] == [
        "integer",
        "null",
    ]


def test_zero_parameter_tool_is_an_empty_strict_object(twiggy_tools: list[Tool]) -> None:
    create_cart = next(
        tool for tool in convert_mcp_tools(twiggy_tools) if tool["name"] == "create_cart"
    )

    assert create_cart["parameters"] == {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }


def test_argument_normalization_only_omits_optional_non_nullable_nulls(
    twiggy_tools: list[Tool],
) -> None:
    menu = next(tool for tool in twiggy_tools if tool.name == "get_menu")
    add_to_cart = next(tool for tool in twiggy_tools if tool.name == "add_to_cart")

    normalized_menu = normalize_mcp_arguments(
        menu,
        {
            "restaurant_id": "R001",
            "diet": None,
            "jain_only": None,
            "spice_min": None,
        },
    )
    normalized_cart = normalize_mcp_arguments(
        add_to_cart,
        {"cart_id": "C1", "dish_id": "D1", "quantity": None},
    )

    assert normalized_menu == {
        "restaurant_id": "R001",
        "diet": None,
        "spice_min": None,
    }
    assert normalized_cart == {"cart_id": "C1", "dish_id": "D1"}


def test_argument_normalization_keeps_required_nullable_null(twiggy_tools: list[Tool]) -> None:
    find_restaurants = next(tool for tool in twiggy_tools if tool.name == "find_restaurants")

    assert normalize_mcp_arguments(find_restaurants, {"city": None, "cuisine": None}) == {
        "city": None,
        "cuisine": None,
    }


def test_argument_normalization_keeps_required_nullable_schema_value() -> None:
    tool = _tool(
        "nullable_required",
        _object_schema(
            {"value": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
            ["value"],
        ),
    )

    assert normalize_mcp_arguments(tool, {"value": None}) == {"value": None}


def test_normalizes_nested_optional_non_nullable_defaulted_field() -> None:
    tool = _tool(
        "nested_defaults",
        _object_schema(
            {
                "settings": {
                    "type": "object",
                    "properties": {"retries": {"type": "integer", "default": 3}},
                    "required": [],
                }
            },
            ["settings"],
        ),
    )
    arguments = {"settings": {"retries": None, "extra": "preserved"}, "unrelated": None}
    original = deepcopy(arguments)

    normalized = normalize_mcp_arguments(tool, arguments)

    assert normalized == {"settings": {"extra": "preserved"}, "unrelated": None}
    assert arguments == original


def test_preserves_nested_optional_nullable_null() -> None:
    tool = _tool(
        "nested_nullable",
        _object_schema(
            {
                "settings": {
                    "type": "object",
                    "properties": {"note": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
                    "required": [],
                }
            },
            ["settings"],
        ),
    )

    assert normalize_mcp_arguments(tool, {"settings": {"note": None}}) == {
        "settings": {"note": None}
    }


def test_preserves_required_nullable_nested_null() -> None:
    tool = _tool(
        "nested_required_nullable",
        _object_schema(
            {
                "settings": {
                    "type": "object",
                    "properties": {"note": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
                    "required": ["note"],
                }
            },
            ["settings"],
        ),
    )

    assert normalize_mcp_arguments(tool, {"settings": {"note": None}}) == {
        "settings": {"note": None}
    }


def test_normalizes_objects_inside_arrays() -> None:
    tool = _tool(
        "array_of_objects",
        _object_schema(
            {
                "entries": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "count": {"type": "integer", "default": 1},
                            "label": {"type": "string"},
                        },
                        "required": ["label"],
                    },
                }
            },
            ["entries"],
        ),
    )
    arguments = {
        "entries": [
            {"count": None, "label": "first"},
            {"count": 4, "label": "second"},
        ]
    }
    original = deepcopy(arguments)

    normalized = normalize_mcp_arguments(tool, arguments)

    assert normalized == {"entries": [{"label": "first"}, {"count": 4, "label": "second"}]}
    assert arguments == original


def test_rejects_unsupported_schema_keyword() -> None:
    tool = _tool(
        "future_tool",
        {
            "type": "object",
            "properties": {"query": {"type": "string", "patternProperties": {}}},
            "required": ["query"],
        },
    )

    with pytest.raises(UnsupportedSchemaError, match="patternProperties"):
        convert_mcp_tools([tool])


def test_rejects_open_object_schema_that_conflicts_with_strict_mode() -> None:
    tool = _tool(
        "future_tool",
        {"type": "object", "properties": {}, "additionalProperties": True},
    )

    with pytest.raises(UnsupportedSchemaError, match="additionalProperties"):
        convert_mcp_tools([tool])


def test_recursively_converts_nested_objects_and_array_items() -> None:
    tool = _tool(
        "future_nested_tool",
        _object_schema(
            {
                "payload": {
                    "type": "object",
                    "properties": {
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "label": {"type": "string"},
                    },
                    "required": ["tags"],
                }
            },
            ["payload"],
        ),
    )

    parameters = convert_mcp_tools([tool])[0]["parameters"]
    payload = parameters["properties"]["payload"]
    nested = payload["properties"]

    assert payload["additionalProperties"] is False
    assert set(payload["required"]) == {"tags", "label"}
    assert nested["label"]["type"] == ["string", "null"]
    assert nested["tags"]["items"] == {"type": "string"}
