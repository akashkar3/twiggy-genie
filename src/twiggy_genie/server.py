"""MCP server construction for Twiggy Genie."""

from mcp.server.fastmcp import FastMCP

from twiggy_genie.application.cart import CartService
from twiggy_genie.application.ordering import OrderingService
from twiggy_genie.tools.cart import register_cart_tools
from twiggy_genie.tools.catalog import register_catalog_tools


def create_server(service: OrderingService | None = None) -> FastMCP:
    """Build the MCP server and register its read-only catalog tools.

    An optional service can be injected by tests or embedding applications.
    """
    server = FastMCP("Twiggy Genie")
    ordering_service = service if service is not None else OrderingService()
    cart_service = CartService(ordering_service)
    register_catalog_tools(server, ordering_service)
    register_cart_tools(server, cart_service)
    return server
