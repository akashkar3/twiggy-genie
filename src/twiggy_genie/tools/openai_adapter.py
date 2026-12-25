"""Convert MCP tool schemas into strict OpenAI Responses function tools."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from mcp.types import Tool


class UnsupportedSchemaError(ValueError):
    """Raised when an MCP input schema cannot be represented safely for OpenAI."""


_SUPPORTED_SCHEMA_KEYS = {
    "$defs",
    "$ref",
    "additionalProperties",
    "anyOf",
    "description",
    "enum",
    "exclusiveMaximum",
    "exclusiveMinimum",
    "format",
    "items",
    "maximum",
    "maxItems",
    "maxLength",
    "minimum",
    "minItems",
    "minLength",
    "multipleOf",
    "pattern",
    "properties",
    "required",
    "title",
    "type",
}


def _has_null_branch(schema: Mapping[str, Any]) -> bool:
    """Return whether a schema directly allows the JSON null value."""
    schema_type = schema.get("type")
    if schema_type == "null" or (isinstance(schema_type, list) and "null" in schema_type):
        return True
    if schema.get("enum") is not None and None in schema["enum"]:
        return True

    branches = schema.get("anyOf")
    return isinstance(branches, list) and any(
        isinstance(branch, Mapping) and _has_null_branch(branch) for branch in branches
    )


def _nullable_enum(schema: dict[str, Any], path: str) -> dict[str, Any] | None:
    """Flatten a simple enum-plus-null union into a nullable enum schema."""
    branches = schema.get("anyOf")
    if not isinstance(branches, list):
        return None

    null_branches = [
        branch
        for branch in branches
        if isinstance(branch, Mapping) and branch.get("type") == "null"
    ]
    value_branches = [
        branch
        for branch in branches
        if not (isinstance(branch, Mapping) and branch.get("type") == "null")
    ]
    if len(null_branches) != 1 or len(value_branches) != 1:
        return None

    value_branch = value_branches[0]
    if not isinstance(value_branch, Mapping) or "enum" not in value_branch:
        return None

    if not isinstance(value_branch.get("type"), str):
        raise UnsupportedSchemaError(f"{path}: nullable enum must declare a scalar type")

    # Preserve outer annotations and enum-branch constraints while normalizing
    # the union. Any overlapping keyword is ambiguous and is rejected.
    merged = {key: value for key, value in schema.items() if key != "anyOf"}
    for key, value in value_branch.items():
        if key in merged:
            raise UnsupportedSchemaError(f"{path}: conflicting nullable enum keyword {key!r}")
        merged[key] = value
    merged["type"] = [value_branch["type"], "null"]
    if None not in merged["enum"]:
        merged["enum"] = [*merged["enum"], None]
    return merged


def _make_nullable(schema: dict[str, Any], path: str) -> dict[str, Any]:
    """Make an optional property nullable without losing its constraints."""
    normalized_enum = _nullable_enum(schema, path)
    if normalized_enum is not None:
        return normalized_enum

    schema_type = schema.get("type")
    if (
        "enum" in schema
        and isinstance(schema_type, list)
        and "null" in schema_type
        and None not in schema["enum"]
    ):
        schema["enum"] = [*schema["enum"], None]
        return schema

    if _has_null_branch(schema):
        return schema

    if isinstance(schema_type, str):
        schema["type"] = [schema_type, "null"]
        if "enum" in schema and None not in schema["enum"]:
            schema["enum"] = [*schema["enum"], None]
        return schema
    if isinstance(schema_type, list):
        schema["type"] = [*schema_type, "null"]
        if "enum" in schema and None not in schema["enum"]:
            schema["enum"] = [*schema["enum"], None]
        return schema

    if "enum" in schema:
        if None not in schema["enum"]:
            schema["enum"] = [*schema["enum"], None]
        return schema

    if "anyOf" in schema:
        schema["anyOf"].append({"type": "null"})
        return schema
    if "$ref" in schema:
        return {"anyOf": [schema, {"type": "null"}]}

    raise UnsupportedSchemaError(f"{path}: cannot make this optional schema nullable safely")


def _convert_schema(schema: object, path: str, *, optional: bool = False) -> dict[str, Any]:
    """Validate and recursively convert one MCP JSON Schema object."""
    if not isinstance(schema, Mapping):
        raise UnsupportedSchemaError(f"{path}: expected a JSON Schema object")
    if any(not isinstance(key, str) for key in schema):
        raise UnsupportedSchemaError(f"{path}: JSON Schema keywords must be strings")

    unsupported = set(schema) - _SUPPORTED_SCHEMA_KEYS - {"default"}
    if unsupported:
        key = min(unsupported)
        raise UnsupportedSchemaError(f"{path}: unsupported JSON Schema keyword {key!r}")

    # Defaults are deliberately consumed: OpenAI strict schemas require the
    # field to be present, while normalize_mcp_arguments restores MCP defaults
    # by omitting null for originally optional, non-nullable fields.
    converted = {
        key: value
        for key, value in schema.items()
        if key not in {"default", "properties", "required", "items", "$defs", "anyOf"}
    }

    if "anyOf" in schema:
        branches = schema["anyOf"]
        if not isinstance(branches, list):
            raise UnsupportedSchemaError(f"{path}.anyOf: expected an array")
        converted["anyOf"] = [
            _convert_schema(branch, f"{path}.anyOf[{index}]")
            for index, branch in enumerate(branches)
        ]

    if "$defs" in schema:
        definitions = schema["$defs"]
        if not isinstance(definitions, Mapping):
            raise UnsupportedSchemaError(f"{path}.$defs: expected an object")
        converted["$defs"] = {
            name: _convert_schema(definition, f"{path}.$defs.{name}")
            for name, definition in definitions.items()
        }

    schema_type = schema.get("type")
    if schema_type == "object" or "properties" in schema:
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, Mapping) or not isinstance(required, list):
            raise UnsupportedSchemaError(f"{path}: object properties/required have invalid shapes")
        if any(not isinstance(name, str) for name in properties):
            raise UnsupportedSchemaError(f"{path}.properties: property names must be strings")
        if any(name not in properties for name in required):
            raise UnsupportedSchemaError(f"{path}.required: names a property that is not defined")

        if "additionalProperties" in schema and schema["additionalProperties"] is not False:
            raise UnsupportedSchemaError(
                f"{path}.additionalProperties: strict tools cannot preserve this open-object rule"
            )
        converted["type"] = "object"
        converted["properties"] = {
            name: _convert_schema(
                property_schema,
                f"{path}.properties.{name}",
                optional=name not in required,
            )
            for name, property_schema in properties.items()
        }
        converted["required"] = list(properties)
        converted["additionalProperties"] = False

    if "items" in schema:
        converted["items"] = _convert_schema(schema["items"], f"{path}.items")

    if optional:
        converted = _make_nullable(converted, path)
    else:
        normalized_enum = _nullable_enum(converted, path)
        if normalized_enum is not None:
            converted = normalized_enum
    return converted


def convert_mcp_tool(tool: Tool) -> dict[str, Any]:
    """Convert one MCP SDK Tool object to an OpenAI Responses function tool."""
    input_schema = _convert_schema(tool.inputSchema, f"tool {tool.name!r}.inputSchema")
    if input_schema.get("type") != "object":
        raise UnsupportedSchemaError(
            f"tool {tool.name!r}.inputSchema: expected a top-level object schema"
        )
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description or "",
        "parameters": input_schema,
        "strict": True,
    }


def convert_mcp_tools(tools: Iterable[Tool]) -> list[dict[str, Any]]:
    """Convert any discovered MCP tools without relying on tool names."""
    return [convert_mcp_tool(tool) for tool in tools]


def _schema_is_nullable(schema: object) -> bool:
    return isinstance(schema, Mapping) and _has_null_branch(schema)


def _resolve_schema_reference(
    schema: Mapping[str, Any], root_schema: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Resolve a local JSON Schema reference used by an MCP input schema."""
    reference = schema.get("$ref")
    if not isinstance(reference, str):
        return schema
    if not reference.startswith("#/$defs/"):
        raise UnsupportedSchemaError(f"unsupported schema reference {reference!r}")

    target: Any = root_schema
    for component in reference[2:].split("/"):
        component = component.replace("~1", "/").replace("~0", "~")
        if not isinstance(target, Mapping) or component not in target:
            raise UnsupportedSchemaError(f"unresolved schema reference {reference!r}")
        target = target[component]
    if not isinstance(target, Mapping):
        raise UnsupportedSchemaError(f"schema reference {reference!r} does not point to an object")

    siblings = {key: value for key, value in schema.items() if key != "$ref"}
    return {**target, **siblings} if siblings else target


def _schema_branch_for_type(
    schema: object,
    expected_type: str,
    root_schema: Mapping[str, Any],
    visited: frozenset[int] = frozenset(),
) -> Mapping[str, Any] | None:
    """Find a schema branch matching an object or array runtime value."""
    if not isinstance(schema, Mapping) or id(schema) in visited:
        return None
    visited = visited | {id(schema)}
    schema = _resolve_schema_reference(schema, root_schema)

    schema_type = schema.get("type")
    if schema_type == expected_type or (
        isinstance(schema_type, list) and expected_type in schema_type
    ):
        return schema

    branches = schema.get("anyOf")
    if isinstance(branches, list):
        for branch in branches:
            match = _schema_branch_for_type(branch, expected_type, root_schema, visited)
            if match is not None:
                return match
    return None


def _normalize_object(
    value: Mapping[str, Any],
    schema: Mapping[str, Any],
    root_schema: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize known fields of one object, preserving unknown fields."""
    object_schema = _schema_branch_for_type(schema, "object", root_schema)
    if object_schema is None:
        return dict(value)

    properties = object_schema.get("properties", {})
    required = set(object_schema.get("required", []))
    if not isinstance(properties, Mapping):
        return dict(value)

    normalized: dict[str, Any] = {}
    for name, item_value in value.items():
        property_schema = properties.get(name)
        if property_schema is None:
            normalized[name] = item_value
            continue
        if item_value is None and name not in required and not _schema_is_nullable(property_schema):
            continue
        normalized[name] = _normalize_value(item_value, property_schema, root_schema)
    return normalized


def _normalize_value(value: Any, schema: object, root_schema: Mapping[str, Any]) -> Any:
    """Recursively normalize nested objects and arrays without mutating inputs."""
    if isinstance(value, Mapping):
        object_schema = _schema_branch_for_type(schema, "object", root_schema)
        if object_schema is not None:
            return _normalize_object(value, schema, root_schema)
        return dict(value)

    if isinstance(value, list):
        array_schema = _schema_branch_for_type(schema, "array", root_schema)
        if array_schema is None or "items" not in array_schema:
            return list(value)
        item_schema = array_schema["items"]
        return [_normalize_value(item, item_schema, root_schema) for item in value]

    return value


def normalize_mcp_arguments(tool: Tool, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively omit optional non-nullable nulls while preserving MCP defaults."""
    input_schema = tool.inputSchema
    if not isinstance(input_schema, Mapping):
        raise UnsupportedSchemaError(f"tool {tool.name!r}.inputSchema: expected an object")
    return _normalize_object(arguments, input_schema, input_schema)
