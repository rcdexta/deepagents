from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from langchain_amber import AmberProvider

if TYPE_CHECKING:
    from collections.abc import Iterator

    from langchain_amber import AmberSandbox

_CONTENT = b"langchain-amber-integration\n"


@pytest.fixture(scope="module")
def sandbox() -> Iterator[AmberSandbox]:
    api_key = os.environ.get("AMBER_API_KEY")
    if not api_key:
        msg = "Missing secret for Amber integration test: set AMBER_API_KEY"
        raise RuntimeError(msg)
    provider = AmberProvider(api_key=api_key)
    backend = provider.get_or_create(ttl_seconds=600)
    try:
        yield backend
    finally:
        try:
            provider.delete(sandbox_id=backend.id)
        finally:
            provider.close()


def test_execute_live(sandbox: AmberSandbox) -> None:
    response = sandbox.execute("printf 'amber-live-ok'")
    assert response.exit_code == 0
    assert response.output == "amber-live-ok"
    assert response.truncated is False


def test_upload_download_live(sandbox: AmberSandbox) -> None:
    path = "/tmp/langchain-amber-integration/data.bin"  # noqa: S108
    uploads = sandbox.upload_files([(path, _CONTENT)])
    assert len(uploads) == 1
    assert uploads[0].error is None

    downloads = sandbox.download_files([path])
    assert len(downloads) == 1
    assert downloads[0].error is None
    assert downloads[0].content == _CONTENT
