from __future__ import annotations

from typing import cast
from unittest.mock import MagicMock

from amber_sdk import (
    AmberApiError,
    AmberConfigError,
    AmberTimeoutError,
    CopyResult,
    ExecResult,
    Sandbox,
)

from langchain_amber import AmberSandbox

_COMMAND_ERROR = 7
_TIMEOUT_EXIT_CODE = 124


def _backend(
    result: ExecResult | None = None,
    *,
    ttl_seconds: int | None = None,
) -> tuple[AmberSandbox, MagicMock]:
    sandbox = MagicMock(spec=Sandbox)
    sandbox.id = "box_aaaaaaaaaaaaaaaa"
    sandbox.exec.return_value = result or ExecResult(exit_code=0)
    return (
        AmberSandbox(
            sandbox=cast("Sandbox", sandbox),
            ttl_seconds=ttl_seconds,
        ),
        sandbox,
    )


def _api_error(message: str, *, status: int = 422) -> AmberApiError:
    return AmberApiError(
        status=status,
        code="copy_failed",
        message=message,
    )


def test_execute_uses_bash_and_combines_output() -> None:
    backend, sandbox = _backend(
        ExecResult(exit_code=_COMMAND_ERROR, stdout=b"out", stderr=b"err")
    )
    response = backend.execute("printf test", timeout=9)
    sandbox.exec.assert_called_once_with(["bash", "-lc", "printf test"], timeout=9)
    assert response.output == "out\nerr"
    assert response.exit_code == _COMMAND_ERROR
    assert response.truncated is False


def test_execute_returns_timeout_response() -> None:
    backend, _ = _backend(ExecResult(exit_code=None, stdout=b"partial", timed_out=True))
    response = backend.execute("sleep 5", timeout=2)
    assert response.output == "partial\nCommand timed out after 2 seconds"
    assert response.exit_code == _TIMEOUT_EXIT_CODE


def test_execute_maps_transport_timeout() -> None:
    backend, sandbox = _backend()
    sandbox.exec.side_effect = AmberTimeoutError("deadline")
    response = backend.execute("sleep 5", timeout=2)
    assert response.output == "Command timed out after 2 seconds"
    assert response.exit_code == _TIMEOUT_EXIT_CODE


def test_upload_validates_paths_and_creates_parent() -> None:
    backend, sandbox = _backend()
    sandbox.upload_bytes.return_value = CopyResult(
        path="/work/data.bin",
        size=4,
        sha256="a" * 64,
    )
    responses = backend.upload_files(
        [("relative", b"bad"), ("/work/data.bin", b"data")]
    )
    assert responses[0].error == "invalid_path"
    assert responses[1].error is None
    sandbox.exec.assert_called_once_with(["mkdir", "-p", "--", "/work"])
    sandbox.upload_bytes.assert_called_once_with("/work/data.bin", b"data")


def test_nul_paths_are_invalid_before_sdk_calls() -> None:
    backend, sandbox = _backend()
    upload = backend.upload_files([("/bad\x00path", b"data")])[0]
    download = backend.download_files(["/bad\x00path"])[0]
    assert upload.error == "invalid_path"
    assert download.error == "invalid_path"
    sandbox.exec.assert_not_called()
    sandbox.upload_bytes.assert_not_called()
    sandbox.download_bytes.assert_not_called()


def test_sdk_config_error_maps_to_invalid_path() -> None:
    backend, sandbox = _backend()
    sandbox.download_bytes.side_effect = AmberConfigError("invalid remote path")
    response = backend.download_files(["/valid-looking"])[0]
    assert response.error == "invalid_path"


def test_upload_maps_permission_error() -> None:
    backend, sandbox = _backend()
    sandbox.upload_bytes.side_effect = _api_error("Permission denied")
    response = backend.upload_files([("/data.bin", b"data")])[0]
    assert response.error == "permission_denied"


def test_upload_maps_missing_parent_error() -> None:
    backend, sandbox = _backend(ExecResult(exit_code=1, stderr=b"No such file"))
    response = backend.upload_files([("/work/data.bin", b"data")])[0]
    assert response.error == "invalid_path"
    sandbox.upload_bytes.assert_not_called()


def test_download_maps_standard_errors() -> None:
    backend, sandbox = _backend()
    sandbox.download_bytes.side_effect = [
        b"ok",
        _api_error("No such file or directory"),
        _api_error("It is not a plain file"),
        _api_error("Permission denied"),
    ]
    responses = backend.download_files(
        ["/ok", "/missing", "/directory", "/private", "relative"]
    )
    assert responses[0].content == b"ok"
    assert [response.error for response in responses[1:]] == [
        "file_not_found",
        "is_directory",
        "permission_denied",
        "invalid_path",
    ]


def test_unknown_file_exception_is_redacted() -> None:
    backend, sandbox = _backend()
    sandbox.download_bytes.side_effect = RuntimeError("10.0.0.8 pin deadbeef")
    response = backend.download_files(["/secret"])[0]
    assert response.error == "Amber file operation failed"


def test_close_stops_lease_heartbeat() -> None:
    backend, sandbox = _backend(ttl_seconds=600)
    heartbeat = sandbox.lease_heartbeat.return_value
    heartbeat.__enter__.assert_called_once_with()
    backend.close()
    heartbeat.__exit__.assert_called_once_with(None, None, None)
    sandbox.close.assert_called_once_with()
