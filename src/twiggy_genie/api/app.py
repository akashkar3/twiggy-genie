"""FastAPI application entry point for M1 authentication APIs."""

from fastapi import FastAPI

from twiggy_genie.api.routes.cart import router as cart_router
from twiggy_genie.api.routes.catalog import router as catalog_router
from twiggy_genie.api.routes.evaluation import router as evaluation_router
from twiggy_genie.api.routes.order import router as order_router
from twiggy_genie.remote_mcp import mount_remote_mcp

app = FastAPI(title="Twiggy Genie API")
app.include_router(evaluation_router)
app.include_router(catalog_router)
app.include_router(cart_router)
app.include_router(order_router)

mount_remote_mcp(app)
