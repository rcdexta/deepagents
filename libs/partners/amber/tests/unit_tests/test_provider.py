from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from amber_sdk import AmberApiError

from langchain_amber.provider import AmberProvider, _default_resolve_env


def _provider(*, api_key: str | None = "test-key") -> tuple[AmberProvider, MagicMock]:
    with patch("langchain_amber.provider.AmberClient") as client_class:
        client = client_class.return_value
        provider = AmberProvider(api_key=api_key)
    return provider, client


def test_prefixed_api_key_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMBER_API_KEY", "plain")
    monkeypatch.setenv("DEEPAGENTS_CODE_AMBER_API_KEY", "prefixed")
    assert _default_resolve_env("AMBER_API_KEY") == "prefixed"


def test_constructor_resolves_api_key() -> None:
    with patch("langchain_amber.provider.AmberClient") as client_class:
        AmberProvider(
            resolve_env_var=lambda name: "resolved" if name == "AMBER_API_KEY" else None
        )
    client_class.assert_called_once_with(api_key="resolved")


def test_get_or_create_passes_creation_options() -> None:
    provider, client = _provider()
    client.create.return_value.id = "box_aaaaaaaaaaaaaaaa"
    sandbox = provider.get_or_create(
        timeout=30,
        size="s",
        template="python",
        network="public",
        ttl_seconds=900,
    )
    client.create.assert_called_once_with(
        "s",
        template="python",
        network="public",
        ready_timeout_ms=30_000,
        ttl_seconds=900,
    )
    assert sandbox.id == "box_aaaaaaaaaaaaaaaa"


def test_private_network_omits_public_network_request() -> None:
    provider, client = _provider()
    client.create.return_value.id = "box_aaaaaaaaaaaaaaaa"
    provider.get_or_create(network="none")
    assert client.create.call_args.kwargs["network"] is None


def test_trusted_allowlist_fails_closed_until_sdk_supports_it() -> None:
    provider, client = _provider()
    with pytest.raises(ValueError, match="not supported"):
        provider.get_or_create(network="trusted", allow_hosts=["example.com"])
    client.create.assert_not_called()


def test_attach_translates_not_found() -> None:
    provider, client = _provider()
    client.get.side_effect = AmberApiError(
        status=404,
        code="not_found",
        message="not found",
    )
    with pytest.raises(KeyError, match="box_aaaaaaaaaaaaaaaa"):
        provider.get_or_create(sandbox_id="box_aaaaaaaaaaaaaaaa")


def test_attach_returns_existing_sandbox() -> None:
    provider, client = _provider()
    client.get.return_value.id = "box_aaaaaaaaaaaaaaaa"
    sandbox = provider.get_or_create(sandbox_id="box_aaaaaaaaaaaaaaaa")
    client.get.assert_called_once_with("box_aaaaaaaaaaaaaaaa")
    assert sandbox.id == "box_aaaaaaaaaaaaaaaa"


def test_delete_uses_client() -> None:
    provider, client = _provider()
    provider.delete(sandbox_id="box_aaaaaaaaaaaaaaaa")
    client.delete.assert_called_once_with("box_aaaaaaaaaaaaaaaa")


def test_close_closes_client() -> None:
    provider, client = _provider()
    provider.close()
    client.close.assert_called_once_with()


def test_unsupported_kwargs_are_rejected() -> None:
    provider, _ = _provider()
    with pytest.raises(TypeError, match="unsupported"):
        provider.get_or_create(unknown=True)
