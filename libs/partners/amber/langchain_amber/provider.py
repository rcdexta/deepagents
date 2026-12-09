"""Amber sandbox lifecycle operations."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from amber_sdk import AmberApiError, AmberClient

from langchain_amber.sandbox import AmberSandbox

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

logger = logging.getLogger(__name__)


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
        self._client = AmberClient(api_key=resolved_key)

    def _attach(self, sandbox_id: str) -> AmberSandbox:
        try:
            sandbox = self._client.get(sandbox_id)
        except AmberApiError as error:
            if error.status not in {404, 410}:
                raise
            raise KeyError(sandbox_id) from error
        return AmberSandbox(sandbox=sandbox)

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
            return self._attach(sandbox_id)
        sandbox = self._client.create(
            size,
            template=template,
            network=_network_for_sdk(network, allow_hosts),
            ready_timeout_ms=timeout * 1000,
            ttl_seconds=ttl_seconds,
        )
        return AmberSandbox(sandbox=sandbox)

    def delete(self, *, sandbox_id: str) -> None:
        """Delete an Amber sandbox.

        Args:
            sandbox_id: Sandbox ID to delete.
        """
        self._client.delete(sandbox_id)

    def close(self) -> None:
        """Close the Amber client's network resources."""
        self._client.close()
