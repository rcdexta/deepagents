"""Amber sandbox backend implementation."""

from __future__ import annotations

import posixpath
from typing import TYPE_CHECKING

from amber_sdk import (
    AmberApiError,
    AmberConfigError,
    AmberError,
    AmberTimeoutError,
    Sandbox,
)
from deepagents.backends.protocol import (
    FILE_NOT_FOUND,
    INVALID_PATH,
    IS_DIRECTORY,
    PERMISSION_DENIED,
    ExecuteResponse,
    FileDownloadResponse,
    FileOperationError,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

_DEFAULT_TIMEOUT = 30 * 60
_GENERIC_FILE_ERROR = "Amber file operation failed"


def _combine_output(stdout: str, stderr: str) -> str:
    if not stderr:
        return stdout
    if not stdout:
        return stderr
    separator = "" if stdout.endswith("\n") else "\n"
    return f"{stdout}{separator}{stderr}"


def _classify_file_error(message: str, *, upload: bool) -> FileOperationError | str:
    lowered = message.casefold()
    if "permission denied" in lowered or "not permitted" in lowered:
        return PERMISSION_DENIED
    if "is a directory" in lowered or "not a plain file" in lowered:
        return IS_DIRECTORY
    missing = "no such file" in lowered or "not found" in lowered
    if missing:
        return INVALID_PATH if upload else FILE_NOT_FOUND
    return message or _GENERIC_FILE_ERROR


def _file_error(error: Exception, *, upload: bool) -> FileOperationError | str:
    if isinstance(error, AmberConfigError):
        return INVALID_PATH
    if isinstance(error, AmberApiError):
        if error.code == "usage":
            return INVALID_PATH
        return _classify_file_error(error.message, upload=upload)
    if isinstance(error, AmberError):
        return str(error)
    return _GENERIC_FILE_ERROR


def _valid_remote_path(path: object) -> bool:
    return isinstance(path, str) and path.startswith("/") and "\x00" not in path


class AmberSandbox(BaseSandbox):
    """Sandbox backend that operates on an Amber sandbox."""

    def __init__(
        self,
        *,
        sandbox: Sandbox,
        ttl_seconds: int | None = None,
    ) -> None:
        """Create a backend wrapping an existing Amber sandbox.

        Args:
            sandbox: Existing Amber sandbox instance to wrap.
            ttl_seconds: Lease duration to maintain, or `None` for no heartbeat.
        """
        self._sandbox = sandbox
        self._lease_heartbeat: AbstractContextManager[None] | None = None
        if ttl_seconds is not None:
            try:
                heartbeat = sandbox.lease_heartbeat(ttl_seconds)
                heartbeat.__enter__()
            except Exception:
                sandbox.close()
                raise
            self._lease_heartbeat = heartbeat

    @property
    def id(self) -> str:
        """Return the Amber sandbox ID."""
        return self._sandbox.id

    def close(self) -> None:
        """Stop lease renewal and close local sandbox resources."""
        heartbeat = self._lease_heartbeat
        self._lease_heartbeat = None
        try:
            if heartbeat is not None:
                heartbeat.__exit__(None, None, None)
        finally:
            self._sandbox.close()

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Execute a shell command inside the sandbox.

        Args:
            command: Shell command string to execute.
            timeout: Maximum time in seconds to wait. The default is 30 minutes.

        Returns:
            The command output, exit code, and truncation state.
        """
        effective_timeout = timeout if timeout is not None else _DEFAULT_TIMEOUT
        try:
            result = self._sandbox.exec(
                ["bash", "-lc", command], timeout=effective_timeout
            )
        except AmberTimeoutError:
            message = f"Command timed out after {effective_timeout} seconds"
            return ExecuteResponse(output=message, exit_code=124, truncated=False)
        output = _combine_output(result.stdout_text, result.stderr_text)
        if result.timed_out:
            message = f"Command timed out after {effective_timeout} seconds"
            output = _combine_output(output, message)
        return ExecuteResponse(
            output=output,
            exit_code=result.returncode,
            truncated=bool(result.dropped_bytes),
        )

    def _ensure_parent(self, path: str) -> FileOperationError | str | None:
        parent = posixpath.dirname(path)
        if parent == "/":
            return None
        try:
            result = self._sandbox.exec(["mkdir", "-p", "--", parent])
        except Exception as error:  # noqa: BLE001
            return _file_error(error, upload=True)
        if result.returncode == 0:
            return None
        message = result.stderr_text.strip() or result.stdout_text.strip()
        return _classify_file_error(message, upload=True)

    def _upload_file(self, path: str, content: bytes) -> FileUploadResponse:
        if not _valid_remote_path(path):
            return FileUploadResponse(path=path, error=INVALID_PATH)
        parent_error = self._ensure_parent(path)
        if parent_error is not None:
            return FileUploadResponse(path=path, error=parent_error)
        try:
            self._sandbox.upload_bytes(path, content)
        except Exception as error:  # noqa: BLE001
            return FileUploadResponse(path=path, error=_file_error(error, upload=True))
        return FileUploadResponse(path=path, error=None)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Upload files, creating writable parent directories when needed.

        Args:
            files: Absolute sandbox paths paired with file contents.

        Returns:
            One result per requested upload.
        """
        return [self._upload_file(path, content) for path, content in files]

    def _download_file(self, path: str) -> FileDownloadResponse:
        if not _valid_remote_path(path):
            return FileDownloadResponse(path=path, content=None, error=INVALID_PATH)
        try:
            content = self._sandbox.download_bytes(path)
        except Exception as error:  # noqa: BLE001
            return FileDownloadResponse(
                path=path,
                content=None,
                error=_file_error(error, upload=False),
            )
        return FileDownloadResponse(path=path, content=content, error=None)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Download files from the sandbox.

        Args:
            paths: Absolute sandbox paths to download.

        Returns:
            One result per requested download.
        """
        return [self._download_file(path) for path in paths]
