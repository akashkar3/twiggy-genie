"""Secure Streamable HTTP MCP server for Twiggy Genie."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.fastmcp import Context, FastMCP
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr
from sqlalchemy.orm import Session

from twiggy_genie.application.auth import AuthenticatedPrincipal, BearerTokenAuthenticator
from twiggy_genie.application.order_management import (
    ConfirmationCartChangedError,
    ConfirmationExpiredError,
    ConfirmationNotFoundError,
    ConfirmationOwnershipError,
    ConfirmationUsedError,
    EmptyCartError,
    HighValueConfirmationRequiredError,
    InvalidOrderTransitionError,
    OrderNotFoundError,
    OrderOwnershipError,
    PersistentOrderService,
)
from twiggy_genie.application.ordering import CatalogItemNotFoundError, OrderingService
from twiggy_genie.application.persistent_cart import (
    ActiveCartNotFoundError,
    CartDietaryRestrictionError,
    CartRestaurantConflictError,
    PersistentCartItemNotFoundError,
    PersistentCartService,
)
from twiggy_genie.data.repository import DatasetLoadError
from twiggy_genie.db.models import UserProfile
from twiggy_genie.db.session import get_session_factory
from twiggy_genie.domain.policies import (
    RestaurantClosedError,
    resolve_profile_policy,
    validate_profile_allergens,
)


class RemoteTokenVerifier(TokenVerifier):
    """Verify opaque Twiggy bearer tokens using the existing database authenticator."""

    async def verify_token(self, token: str) -> AccessToken | None:
        if not isinstance(token, str) or not token:
            return None
        with get_session_factory()() as session:
            principal = BearerTokenAuthenticator().authenticate(session, token)
        if principal is None:
            return None
        return AccessToken(
            token=token,
            client_id=str(principal.user_id),
            scopes=["twiggy"],
            expires_at=None,
            subject=str(principal.user_id),
        )


def _principal_from_context(ctx: Context) -> AuthenticatedPrincipal:
    request = ctx.request_context.request
    if request is None:
        raise PermissionError("Remote MCP request context is required.")
    authorization = request.headers.get("authorization")
    if not authorization or not authorization.lower().startswith("bearer "):
        raise PermissionError("A valid bearer token is required.")
    token = authorization[7:].strip()
    with get_session_factory()() as session:
        principal = BearerTokenAuthenticator().authenticate(session, token)
    if principal is None:
        raise PermissionError("A valid bearer token is required.")
    return principal


def _profile(session: Session, user_id) -> UserProfile:
    profile = session.get(UserProfile, user_id)
    if profile is None:
        raise LookupError("Authenticated user profile not found.")
    return profile


def _error(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message}}


def _catalog_error(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, CatalogItemNotFoundError):
        code = "unknown_dish" if str(exc).startswith("Dish ") else "unknown_restaurant"
        return _error(code, str(exc))
    if isinstance(exc, RestaurantClosedError):
        return _error("restaurant_closed", str(exc))
    if isinstance(exc, DatasetLoadError):
        return _error("dataset_error", "Catalog data is temporarily unavailable.")
    if isinstance(exc, (TypeError, ValueError)):
        return _error("invalid_argument", str(exc))
    return _error("internal_error", "The MCP operation could not be completed.")


class CartItemInput(BaseModel):
    """Strict add-to-cart argument model."""

    model_config = ConfigDict(extra="forbid", strict=True)
    dish_id: StrictStr = Field(min_length=1, max_length=64)
    quantity: StrictInt = Field(default=1, gt=0)


class PlaceOrderInput(BaseModel):
    """Strict confirmation input; no order fields are accepted from clients."""

    model_config = ConfigDict(extra="forbid", strict=True)
    confirmation_id: StrictStr = Field(min_length=1, max_length=64)


class TrackOrderInput(BaseModel):
    """Strict order ownership lookup input."""

    model_config = ConfigDict(extra="forbid", strict=True)
    order_id: StrictStr = Field(min_length=1, max_length=64)


class CancelOrderInput(BaseModel):
    """Strict order cancellation input."""

    model_config = ConfigDict(extra="forbid", strict=True)
    order_id: StrictStr = Field(min_length=1, max_length=64)


def create_remote_mcp_server(ordering_service: OrderingService | None = None) -> FastMCP:
    """Create the remote MCP server with exactly the eight required tools."""
    server = FastMCP(
        "Twiggy Genie Remote MCP",
        streamable_http_path="/",
        stateless_http=True,
        json_response=True,
    )
    ordering = ordering_service or OrderingService()

    @server.tool()
    def search_restaurants(
        city: Annotated[StrictStr | None, Field(min_length=1, max_length=128)] = None,
        cuisine: Annotated[StrictStr | None, Field(min_length=1, max_length=128)] = None,
        diet: Annotated[str | None, Field(pattern="^(veg|egg|nonveg)$")] = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Search restaurants using the authenticated profile and trusted catalog."""
        try:
            if ctx is None:
                raise PermissionError("Remote MCP context is required.")
            principal = _principal_from_context(ctx)
            with get_session_factory()() as session:
                profile = _profile(session, principal.user_id)
            effective_city = profile.city
            if city is not None and city.strip().casefold() != effective_city.strip().casefold():
                return _error("invalid_argument", "city cannot differ from the profile city")
            effective_diet, jain_only = resolve_profile_policy(
                profile.diet,
                requested_diet=(diet if diet is not None else None),
            )
            allergens = validate_profile_allergens(profile.allergens)
            restaurants = ordering.find_restaurants(
                city=effective_city,
                cuisine=cuisine,
                diet=effective_diet,
                excluded_allergens=allergens,
                jain_only=jain_only,
            )
            return {
                "ok": True,
                "count": len(restaurants),
                "restaurants": [
                    {
                        "id": item.id,
                        "name": item.name,
                        "city": item.city,
                        "cuisine": item.cuisine,
                        "rating": item.rating,
                        "is_open": item.is_open,
                        "price_band": item.price_band,
                    }
                    for item in restaurants
                ],
            }
        except PermissionError as exc:
            return _error("authentication_required", str(exc))
        except Exception as exc:  # noqa: BLE001
            return _catalog_error(exc)

    @server.tool()
    def get_menu(
        restaurant_id: Annotated[StrictStr, Field(min_length=1, max_length=64)],
        excluded_allergens: list[StrictStr] | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Get a restaurant menu revalidated against the authenticated profile."""
        try:
            if ctx is None:
                raise PermissionError("Remote MCP context is required.")
            principal = _principal_from_context(ctx)
            with get_session_factory()() as session:
                profile = _profile(session, principal.user_id)
            diet, jain_only = resolve_profile_policy(profile.diet)
            allergens = list(validate_profile_allergens(profile.allergens))
            if excluded_allergens:
                allergens.extend(excluded_allergens)
            dishes = ordering.get_menu(
                restaurant_id,
                diet=diet,
                excluded_allergens=allergens,
                jain_only=jain_only,
            )
            return {
                "ok": True,
                "restaurant_id": restaurant_id.strip(),
                "count": len(dishes),
                "dishes": [
                    {
                        "id": item.id,
                        "restaurant_id": item.restaurant_id,
                        "name": item.name,
                        "veg_type": item.veg_type,
                        "jain_friendly": item.jain_friendly,
                        "allergens": list(item.allergens),
                        "spice_level": item.spice_level,
                        "price_rupees": item.price,
                        "prep_minutes": item.prep_minutes,
                        "rating": item.rating,
                    }
                    for item in dishes
                ],
            }
        except PermissionError as exc:
            return _error("authentication_required", str(exc))
        except Exception as exc:  # noqa: BLE001
            return _catalog_error(exc)

    @server.tool()
    def add_to_cart(arguments: CartItemInput, ctx: Context | None = None) -> dict[str, Any]:
        """Add a positive-quantity dish to the authenticated user's persistent cart."""
        try:
            if ctx is None:
                raise PermissionError("Remote MCP context is required.")
            principal = _principal_from_context(ctx)
            with get_session_factory()() as session:
                profile = _profile(session, principal.user_id)
                service = PersistentCartService(session, ordering)
                cart = service.add_item(
                    principal.user_id,
                    profile,
                    arguments.dish_id,
                    arguments.quantity,
                )
                summary = service.summarize(cart)
                session.commit()
            return {
                "ok": True,
                "cart_id": summary.cart_id,
                "restaurant_id": summary.restaurant_id,
                "status": summary.status,
                "subtotal_rupees": summary.subtotal_rupees,
                "items": [
                    {
                        "dish_id": item.dish_id,
                        "dish_name": item.dish_name,
                        "quantity": item.quantity,
                        "unit_price_rupees": item.unit_price_rupees,
                        "line_total_rupees": item.line_total_rupees,
                    }
                    for item in summary.items
                ],
            }
        except Exception as exc:  # noqa: BLE001
            return _remote_service_error(exc)

    @server.tool()
    def view_cart(ctx: Context | None = None) -> dict[str, Any]:
        """View the authenticated user's active persistent cart."""
        try:
            if ctx is None:
                raise PermissionError("Remote MCP context is required.")
            principal = _principal_from_context(ctx)
            with get_session_factory()() as session:
                service = PersistentCartService(session, ordering)
                cart = service.get_active_cart(principal.user_id)
                summary = service.summarize(cart)
            return {
                "ok": True,
                "cart_id": summary.cart_id,
                "restaurant_id": summary.restaurant_id,
                "status": summary.status,
                "subtotal_rupees": summary.subtotal_rupees,
                "items": [
                    {
                        "dish_id": item.dish_id,
                        "dish_name": item.dish_name,
                        "quantity": item.quantity,
                        "unit_price_rupees": item.unit_price_rupees,
                        "line_total_rupees": item.line_total_rupees,
                    }
                    for item in summary.items
                ],
            }
        except Exception as exc:  # noqa: BLE001
            return _remote_service_error(exc)

    @server.tool()
    def preview_order(
        high_value_confirmed: StrictBool = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Preview, or explicitly confirm, the active cart snapshot."""
        try:
            if ctx is None:
                raise PermissionError("Remote MCP context is required.")
            principal = _principal_from_context(ctx)
            with get_session_factory()() as session:
                profile = _profile(session, principal.user_id)
                service = PersistentOrderService(session, ordering)
                preview = service.preview_order(
                    principal.user_id,
                    profile,
                    high_value_confirmed=high_value_confirmed,
                )
                session.commit()
            return {
                "ok": True,
                "confirmation_id": preview.confirmation_id,
                "cart_id": preview.cart_id,
                "restaurant_id": preview.restaurant_id,
                "delivery_address": preview.delivery_address,
                "total_rupees": preview.total_rupees,
                "currency": "INR",
                "expires_at": preview.expires_at.isoformat(),
                "high_value_confirmation_required": preview.high_value_confirmation_required,
                "high_value_confirmed": preview.high_value_confirmed,
                "items": [
                    {
                        "dish_id": item.dish_id,
                        "dish_name": item.dish_name,
                        "quantity": item.quantity,
                        "unit_price_rupees": item.unit_price_rupees,
                        "line_total_rupees": item.line_total_rupees,
                    }
                    for item in preview.items
                ],
            }
        except Exception as exc:  # noqa: BLE001
            return _remote_service_error(exc)

    @server.tool()
    def place_order(arguments: PlaceOrderInput, ctx: Context | None = None) -> dict[str, Any]:
        """Place an order only with a valid, unused, unexpired cart confirmation."""
        try:
            if ctx is None:
                raise PermissionError("Remote MCP context is required.")
            principal = _principal_from_context(ctx)
            confirmation_id = __import__("uuid").UUID(arguments.confirmation_id)
            with get_session_factory()() as session:
                profile = _profile(session, principal.user_id)
                service = PersistentOrderService(session, ordering)
                order = service.place_confirmed_order(principal.user_id, profile, confirmation_id)
                summary = service.summarize(order)
                session.commit()
            return {"ok": True, "order": _order_payload(summary)}
        except Exception as exc:  # noqa: BLE001
            return _remote_service_error(exc)

    @server.tool()
    def track_order(arguments: TrackOrderInput, ctx: Context | None = None) -> dict[str, Any]:
        """Track an owned order by ID."""
        try:
            if ctx is None:
                raise PermissionError("Remote MCP context is required.")
            principal = _principal_from_context(ctx)
            order_id = __import__("uuid").UUID(arguments.order_id)
            with get_session_factory()() as session:
                service = PersistentOrderService(session, ordering)
                order = service.get_order(principal.user_id, order_id)
            return {
                "ok": True,
                "order_id": str(order.id),
                "status": order.status,
                "updated_at": order.updated_at.isoformat(),
            }
        except Exception as exc:  # noqa: BLE001
            return _remote_service_error(exc)

    @server.tool()
    def cancel_order(arguments: CancelOrderInput, ctx: Context | None = None) -> dict[str, Any]:
        """Cancel an owned order when its current lifecycle status permits cancellation."""
        try:
            if ctx is None:
                raise PermissionError("Remote MCP context is required.")
            principal = _principal_from_context(ctx)
            order_id = __import__("uuid").UUID(arguments.order_id)
            with get_session_factory()() as session:
                service = PersistentOrderService(session, ordering)
                order = service.cancel_order(principal.user_id, order_id)
                summary = service.summarize(order)
                session.commit()
            return {"ok": True, "order": _order_payload(summary)}
        except Exception as exc:  # noqa: BLE001
            return _remote_service_error(exc)

    return server


def _order_payload(summary) -> dict[str, Any]:
    return {
        "order_id": summary.order_id,
        "restaurant_id": summary.restaurant_id,
        "status": summary.status,
        "total_rupees": summary.total_rupees,
        "currency": "INR",
        "delivery_address": summary.delivery_address,
        "created_at": summary.created_at.isoformat(),
        "updated_at": summary.updated_at.isoformat(),
        "items": [
            {
                "dish_id": item.dish_id,
                "dish_name": item.dish_name,
                "quantity": item.quantity,
                "unit_price_rupees": item.unit_price_rupees,
                "line_total_rupees": item.line_total_rupees,
            }
            for item in summary.items
        ],
    }


def _remote_service_error(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, PermissionError):
        return _error("authentication_required", str(exc))
    if isinstance(
        exc,
        (
            OrderNotFoundError,
            ConfirmationNotFoundError,
            ActiveCartNotFoundError,
            PersistentCartItemNotFoundError,
        ),
    ):
        return _error("not_found", str(exc))
    if isinstance(exc, (OrderOwnershipError, ConfirmationOwnershipError)):
        return _error("not_found", "The requested resource was not found.")
    if isinstance(exc, ConfirmationExpiredError):
        return _error("confirmation_expired", str(exc))
    if isinstance(exc, ConfirmationUsedError):
        return _error("confirmation_already_used", str(exc))
    if isinstance(exc, ConfirmationCartChangedError):
        return _error("cart_changed", str(exc))
    if isinstance(exc, (EmptyCartError, CartRestaurantConflictError)):
        return _error("cart_invalid", str(exc))
    if isinstance(exc, (CartDietaryRestrictionError,)):
        return _error("dietary_restriction", str(exc))
    if isinstance(exc, RestaurantClosedError):
        return _error("restaurant_closed", str(exc))
    if isinstance(exc, InvalidOrderTransitionError):
        return _error("invalid_transition", str(exc))
    if isinstance(exc, CatalogItemNotFoundError):
        return _catalog_error(exc)
    if isinstance(exc, DatasetLoadError):
        return _error("dataset_error", "Catalog data is temporarily unavailable.")
    if isinstance(exc, LookupError):
        return _error("not_found", str(exc))
    if isinstance(exc, (TypeError, ValueError)):
        return _error("invalid_argument", str(exc))
    if isinstance(exc, HighValueConfirmationRequiredError):
        return _error("high_value_confirmation_required", str(exc))
    return _error("internal_error", "The MCP operation could not be completed.")


class _LifespanMCPProxy:
    """Route MCP requests to a fresh MCP ASGI app for each application lifespan."""

    def __init__(self) -> None:
        self.app = None

    async def __call__(self, scope, receive, send) -> None:
        if self.app is None:
            return
        await self.app(scope, receive, send)


def mount_remote_mcp(app: FastAPI) -> None:
    """Mount MCP at /mcp with fresh session state for every FastAPI lifespan startup."""
    proxy = _LifespanMCPProxy()

    @app.middleware("http")
    async def authenticate_mcp_requests(request: Request, call_next):
        if not request.url.path.startswith("/mcp"):
            return await call_next(request)
        authorization = request.headers.get("authorization")
        if not authorization or not authorization.lower().startswith("bearer "):
            return _unauthorized()
        token = authorization[7:].strip()
        with get_session_factory()() as session:
            principal = BearerTokenAuthenticator().authenticate(session, token)
        if principal is None:
            return _unauthorized()
        request.scope["twiggy_principal"] = principal
        return await call_next(request)

    app.mount("/mcp", proxy)

    @asynccontextmanager
    async def mcp_lifespan(_app: FastAPI):
        remote = create_remote_mcp_server()
        mcp_app = remote.streamable_http_app()
        proxy.app = mcp_app
        try:
            async with remote.session_manager.run():
                yield
        finally:
            proxy.app = None

    app.router.lifespan_context = mcp_lifespan


def _unauthorized() -> JSONResponse:
    return JSONResponse(
        status_code=401,
        content={
            "error": "invalid_token",
            "error_description": "A valid bearer token is required.",
        },
        headers={"WWW-Authenticate": "Bearer"},
    )
