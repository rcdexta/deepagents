from __future__ import annotations

from unittest.mock import MagicMock, call, patch

import pytest
from amber_sdk import AmberApiError

from langchain_amber.provider import AmberProvider, _default_resolve_env

_FIRST_PASS_KEYS = "first-signing-key"  # noqa: S105 - public verification key
_SECOND_PASS_KEYS = "second-signing-key"  # noqa: S105 - public verification key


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
    client_class.assert_called_once_with(
        api_key="resolved",
        site_url=None,
        site_address=None,
        site_pin=None,
        pass_pubkeys=None,
    )


def test_constructor_resolves_full_bundle_per_instance() -> None:
    first = {
        "AMBER_API_KEY": "first-key",
        "AMBER_SITE_URL": "https://first.example",
        "AMBER_SITE_ADDRESS": "192.0.2.1:443",
        "AMBER_SITE_PIN": "a" * 64,
        "AMBER_PASS_PUBKEYS": _FIRST_PASS_KEYS,
    }
    second = {
        "AMBER_API_KEY": "second-key",
        "AMBER_SITE_URL": "https://second.example",
        "AMBER_SITE_ADDRESS": "192.0.2.2:443",
        "AMBER_SITE_PIN": "b" * 64,
        "AMBER_PASS_PUBKEYS": _SECOND_PASS_KEYS,
    }
    with patch("langchain_amber.provider.AmberClient") as client_class:
        AmberProvider(resolve_env_var=first.get)
        AmberProvider(resolve_env_var=second.get)
    client_class.assert_has_calls(
        [
            call(
                api_key="first-key",
                site_url="https://first.example",
                site_address="192.0.2.1:443",
                site_pin="a" * 64,
                pass_pubkeys=_FIRST_PASS_KEYS,
            ),
            call(
                api_key="second-key",
                site_url="https://second.example",
                site_address="192.0.2.2:443",
                site_pin="b" * 64,
                pass_pubkeys=_SECOND_PASS_KEYS,
            ),
        ]
    )


def test_get_or_create_passes_creation_options() -> None:
    provider, client = _provider()
    client.create.return_value.id = "box_aaaaaaaaaaaaaaaa"
    with patch("langchain_amber.provider.secrets.token_hex", return_value="a" * 16):
        sandbox = provider.get_or_create(
            timeout=30,
            size="s",
            template="python",
            network="public",
            ttl_seconds=900,
        )
    client.create.assert_called_once_with(
        "s",
        name="deepagents-aaaaaaaaaaaaaaaa",
        template="python",
        network="public",
        ready_timeout_ms=30_000,
        ttl_seconds=900,
        idempotency_key="deepagents-aaaaaaaaaaaaaaaa",
    )
    client.create.return_value.lease_heartbeat.assert_called_once_with(900)
    assert sandbox.id == "box_aaaaaaaaaaaaaaaa"


def test_ambiguous_create_sweeps_unique_name() -> None:
    provider, client = _provider()
    error = AmberApiError(status=504, code="gateway_timeout", message="timed out")
    orphan = MagicMock(id="box_bbbbbbbbbbbbbbbb")
    client.create.side_effect = error
    client.list.return_value = [orphan]
    with (
        patch("langchain_amber.provider.secrets.token_hex", return_value="b" * 16),
        pytest.raises(AmberApiError) as raised,
    ):
        provider.get_or_create()
    assert raised.value is error
    client.list.assert_called_once_with(name="deepagents-bbbbbbbbbbbbbbbb")
    client.delete.assert_called_once_with("box_bbbbbbbbbbbbbbbb")


def test_finite_lease_heartbeat_stops_before_delete() -> None:
    provider, client = _provider()
    sandbox = client.create.return_value
    sandbox.id = "box_aaaaaaaaaaaaaaaa"
    heartbeat = sandbox.lease_heartbeat.return_value
    with patch("langchain_amber.provider.secrets.token_hex", return_value="c" * 16):
        provider.get_or_create(ttl_seconds=600)
    heartbeat.__enter__.assert_called_once_with()
    provider.delete(sandbox_id=sandbox.id)
    heartbeat.__exit__.assert_called_once_with(None, None, None)
    sandbox.close.assert_called_once_with()
    client.delete.assert_called_once_with(sandbox.id)


def test_no_lease_heartbeat_for_persistent_sandbox() -> None:
    provider, client = _provider()
    client.create.return_value.id = "box_aaaaaaaaaaaaaaaa"
    with patch("langchain_amber.provider.secrets.token_hex", return_value="d" * 16):
        provider.get_or_create(ttl_seconds=None)
    client.create.return_value.lease_heartbeat.assert_not_called()


def test_provider_close_stops_all_lease_heartbeats() -> None:
    provider, client = _provider()
    first = MagicMock(id="box_aaaaaaaaaaaaaaaa")
    second = MagicMock(id="box_bbbbbbbbbbbbbbbb")
    client.create.side_effect = [first, second]
    with patch(
        "langchain_amber.provider.secrets.token_hex",
        side_effect=["e" * 16, "f" * 16],
    ):
        provider.get_or_create(ttl_seconds=600)
        provider.get_or_create(ttl_seconds=900)
    provider.close()
    first.lease_heartbeat.return_value.__exit__.assert_called_once_with(
        None, None, None
    )
    second.lease_heartbeat.return_value.__exit__.assert_called_once_with(
        None, None, None
    )
    first.close.assert_called_once_with()
    second.close.assert_called_once_with()
    client.close.assert_called_once_with()


def test_heartbeat_init_failure_deletes_created_sandbox() -> None:
    provider, client = _provider()
    sandbox = client.create.return_value
    sandbox.id = "box_aaaaaaaaaaaaaaaa"
    error = AmberApiError(status=503, code="unavailable", message="unavailable")
    sandbox.lease_heartbeat.return_value.__enter__.side_effect = error
    with (
        patch("langchain_amber.provider.secrets.token_hex", return_value="0" * 16),
        pytest.raises(AmberApiError) as raised,
    ):
        provider.get_or_create(ttl_seconds=600)
    assert raised.value is error
    sandbox.close.assert_called_once_with()
    client.delete.assert_called_once_with(sandbox.id)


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
