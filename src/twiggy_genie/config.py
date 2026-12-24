"""Application configuration and OpenAI client construction."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ConfigurationError(RuntimeError):
    """Raised when required local application configuration is missing."""


def get_openai_api_key() -> str:
    """Load and return the configured API key without exposing it."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key is None or not api_key.strip():
        raise ConfigurationError(
            "OPENAI_API_KEY is not configured. Set it in the project .env file."
        )
    return api_key.strip()


def create_openai_client() -> OpenAI:
    """Construct one OpenAI SDK client using the local configuration."""
    return OpenAI(api_key=get_openai_api_key())


@dataclass(frozen=True)
class RemoteMCPSettings:
    """Authenticated remote MCP connection settings."""

    server_url: str
    bearer_token: str


def get_remote_mcp_settings() -> RemoteMCPSettings | None:
    """Return remote MCP settings when explicitly configured; never print credentials."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    server_url = os.getenv("TWIGGY_MCP_URL") or os.getenv("MCP_SERVER_URL")
    bearer_token = (
        os.getenv("TWIGGY_MCP_BEARER_TOKEN")
        or os.getenv("TWIGGY_BEARER_TOKEN")
        or os.getenv("MCP_BEARER_TOKEN")
    )
    if server_url is None:
        return None
    server_url = server_url.strip().rstrip("/")
    if not server_url:
        raise ConfigurationError("TWIGGY_MCP_URL must not be empty.")
    if not bearer_token or not bearer_token.strip():
        raise ConfigurationError("A bearer token is required for the remote MCP server.")
    if not server_url.startswith(("http://", "https://")):
        raise ConfigurationError("TWIGGY_MCP_URL must use HTTP or HTTPS.")
    return RemoteMCPSettings(server_url=server_url, bearer_token=bearer_token.strip())


def create_remote_mcp_http_headers(settings: RemoteMCPSettings) -> dict[str, str]:
    """Return the bearer header used by the local Streamable HTTP MCP client."""
    return {"Authorization": f"Bearer {settings.bearer_token}"}
