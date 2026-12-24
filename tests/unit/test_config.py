"""Unit tests for local application configuration."""

from __future__ import annotations

import pytest

import twiggy_genie.config as config_module


def test_missing_openai_api_key_raises_clear_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(config_module, "load_dotenv", lambda **_kwargs: False)

    with pytest.raises(config_module.ConfigurationError, match="OPENAI_API_KEY is not configured"):
        config_module.get_openai_api_key()


def test_remote_mcp_settings_require_url_and_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TWIGGY_MCP_URL", raising=False)
    monkeypatch.delenv("MCP_SERVER_URL", raising=False)
    monkeypatch.delenv("TWIGGY_MCP_BEARER_TOKEN", raising=False)
    monkeypatch.delenv("TWIGGY_BEARER_TOKEN", raising=False)
    monkeypatch.delenv("MCP_BEARER_TOKEN", raising=False)
    monkeypatch.setattr(config_module, "load_dotenv", lambda **_kwargs: False)

    assert config_module.get_remote_mcp_settings() is None


def test_remote_mcp_http_headers_use_bearer_auth_without_secret_in_url() -> None:
    settings = config_module.RemoteMCPSettings(
        server_url="https://mcp.example.test/mcp",
        bearer_token="secret-token",
    )

    headers = config_module.create_remote_mcp_http_headers(settings)

    assert headers == {"Authorization": "Bearer secret-token"}
    assert settings.bearer_token not in settings.server_url
