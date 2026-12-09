"""Amber sandbox lifecycle operations."""

from __future__ import annotations

import logging
import os
import secrets
from typing import TYPE_CHECKING

from amber_sdk import AmberApiError, AmberClient, AmberTimeoutError

from langchain_amber.sandbox import AmberSandbox

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from amber_sdk import Sandbox

logger = logging.getLogger(__name__)

_SERVER_ERROR_STATUS = 500


def _default_resolve_env(name: str) -> str | None:
    """Resolve an environment variable with the Deep Agents prefix override."""
    if not name.startswith("DEEPAGENTS_CODE_"):
        prefixed = f"DEEPAGENTS_CODE_{name}"
        if prefixed in os.environ:
            value = os.environ[prefixed]
            if not value:
                logger.debug("%s is set but empty; treating as unset", prefixed)
            return value or None
    value = os.environ.get(name)
    if name in os.environ and not value:
        logger.debug("%s is set but empty; treating as unset", name)
    return value or None


def _network_for_sdk(network: str, allow_hosts: Sequence[str] | None) -> str | None:
    if allow_hosts is not None or network == "trusted":
        msg = (
            "Trusted host allowlists are not supported by amber-sandbox 0.2.x; "
            "upgrade when that SDK capability is released"
        )
        raise ValueError(msg)
    if network == "public":
        return "public"
    if network == "none":
        return None
    msg = "network must be 'public', 'none', or 'trusted'"
    raise ValueError(msg)


class AmberProvider:
    """Create, attach, and delete Amber sandboxes."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        resolve_env_var: Callable[[str], str | None] | None = None,
    ) -> None:
        """Initialize the provider.

        Args:
            api_key: Amber API key. When omitted, environment and local Amber
                credentials are used.
            resolve_env_var: Optional environment lookup function.
        """
        resolver = resolve_env_var or _default_resolve_env
        resolved_key = api_key if api_key is not None else resolver("AMBER_API_KEY")
        self._client = AmberClient(
            api_key=resolved_key,
            site_url=resolver("AMBER_SITE_URL"),
            site_address=resolver("AMBER_SITE_ADDRESS"),
            site_pin=resolver("AMBER_SITE_PIN"),
            pass_pubkeys=resolver("AMBER_PASS_PUBKEYS"),
        )
        self._sandboxes: set[AmberSandbox] = set()

    def _wrap(
        self,
        sandbox: Sandbox,
        ttl_seconds: int | None,
        *,
        delete_on_error: bool,
    ) -> AmberSandbox:
        try:
            backend = AmberSandbox(sandbox=sandbox, ttl_seconds=ttl_seconds)
        except Exception:
            if delete_on_error:
                self._delete_after_init_failure(sandbox.id)
            raise
        self._sandboxes.add(backend)
        return backend

    def _delete_after_init_failure(self, sandbox_id: str) -> None:
        try:
            self._client.delete(sandbox_id)
        except Exception:  # noqa: BLE001
            logger.warning(
                "Could not delete Amber sandbox after backend initialization failed"
            )

    def _attach(self, sandbox_id: str, ttl_seconds: int | None) -> AmberSandbox:
        try:
            sandbox = self._client.get(sandbox_id)
        except AmberApiError as error:
            if error.status not in {404, 410}:
                raise
            raise KeyError(sandbox_id) from error
        return self._wrap(sandbox, ttl_seconds, delete_on_error=False)

    def _sweep_failed_create(self, name: str) -> None:
        try:
            sandboxes = self._client.list(name=name)
        except Exception:  # noqa: BLE001
            logger.warning("Could not list an ambiguous Amber create")
            return
        for sandbox in sandboxes:
            try:
                self._client.delete(sandbox.id)
            except Exception:  # noqa: BLE001
                logger.warning("Could not delete an ambiguously created Amber sandbox")

    def _close_backends(self, sandbox_id: str | None = None) -> None:
        for backend in tuple(self._sandboxes):
            if sandbox_id is not None and backend.id != sandbox_id:
                continue
            self._sandboxes.discard(backend)
            try:
                backend.close()
            except Exception:  # noqa: BLE001
                logger.warning("Could not close an Amber sandbox backend")

    def get_or_create(  # noqa: PLR0913
        self,
        *,
        sandbox_id: str | None = None,
        timeout: int = 180,
        size: str = "mu",
        template: str | None = None,
        network: str = "public",
        allow_hosts: Sequence[str] | None = None,
        ttl_seconds: int | None = 3600,
        **kwargs: object,
    ) -> AmberSandbox:
        """Return a backend for an existing or newly created sandbox.

        Args:
            sandbox_id: Existing sandbox ID to attach to, or `None` to create.
            timeout: Maximum sandbox readiness wait in seconds.
            size: Amber sandbox size.
            template: Optional Amber template name.
            network: `public` or `none` with amber-sandbox 0.2.x.
            allow_hosts: Reserved for trusted host allowlists in a future SDK.
            ttl_seconds: Lease duration in seconds, or `None` for no lease.
            **kwargs: Unsupported arguments.

        Returns:
            Connected `AmberSandbox`.

        Raises:
            KeyError: If `sandbox_id` does not exist.
            TypeError: If unsupported keyword arguments are supplied.
            ValueError: If the requested network policy is not supported safely.
        """
        if kwargs:
            msg = f"Received unsupported arguments: {list(kwargs)}"
            raise TypeError(msg)
        if sandbox_id is not None:
            return self._attach(sandbox_id, ttl_seconds)
        create_id = f"deepagents-{secrets.token_hex(8)}"
        try:
            sandbox = self._client.create(
                size,
                name=create_id,
                template=template,
                network=_network_for_sdk(network, allow_hosts),
                ready_timeout_ms=timeout * 1000,
                ttl_seconds=ttl_seconds,
                idempotency_key=create_id,
            )
        except (AmberApiError, AmberTimeoutError) as error:
            if (
                isinstance(error, AmberTimeoutError)
                or error.status >= _SERVER_ERROR_STATUS
            ):
                self._sweep_failed_create(create_id)
            raise
        return self._wrap(sandbox, ttl_seconds, delete_on_error=True)

    def delete(self, *, sandbox_id: str) -> None:
        """Delete an Amber sandbox.

        Args:
            sandbox_id: Sandbox ID to delete.
        """
        self._close_backends(sandbox_id)
        self._client.delete(sandbox_id)

    def close(self) -> None:
        """Close the Amber client's network resources."""
        self._close_backends()
        self._client.close()
