"""FastAPI application entry point for M1 authentication APIs."""

from pathlib import Path

from fastapi import FastAPI, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from twiggy_genie.api.routes.cart import router as cart_router
from twiggy_genie.api.routes.catalog import router as catalog_router
from twiggy_genie.api.routes.evaluation import router as evaluation_router
from twiggy_genie.api.routes.order import router as order_router
from twiggy_genie.db.config import DatabaseConfigurationError
from twiggy_genie.remote_mcp import mount_remote_mcp

# Repo-root /frontend — static UI only; no commerce logic lives here.
_FRONTEND_DIR = Path(__file__).resolve().parents[3] / "frontend"

app = FastAPI(title="Twiggy Genie API")


@app.exception_handler(DatabaseConfigurationError)
def handle_database_configuration_error(_request, _exc: DatabaseConfigurationError) -> JSONResponse:
    """Fail safely without exposing environment values or connection strings."""
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Database configuration is unavailable."},
    )


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    """Lightweight liveness endpoint with no database or secret access."""
    return {"status": "ok"}


app.include_router(evaluation_router)
app.include_router(catalog_router)
app.include_router(cart_router)
app.include_router(order_router)

mount_remote_mcp(app)


def _mount_frontend_static(application: FastAPI) -> None:
    """Serve the plain HTML/CSS/JS UI on the same origin as the API.

    Registers only ``/``, ``/css``, and ``/js``. Existing API and MCP routes are
    unchanged. Missing frontend directories are skipped so API tests still boot.
    """
    if not _FRONTEND_DIR.is_dir():
        return

    index_path = _FRONTEND_DIR / "index.html"
    css_dir = _FRONTEND_DIR / "css"
    js_dir = _FRONTEND_DIR / "js"

    if index_path.is_file():

        @application.get("/", include_in_schema=False)
        def serve_frontend_index() -> FileResponse:
            return FileResponse(index_path)

    if css_dir.is_dir():
        application.mount("/css", StaticFiles(directory=css_dir), name="frontend-css")
    if js_dir.is_dir():
        application.mount("/js", StaticFiles(directory=js_dir), name="frontend-js")


_mount_frontend_static(app)
