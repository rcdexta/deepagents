from __future__ import annotations

import langchain_amber
from langchain_amber import AmberProvider, AmberSandbox


def test_public_exports() -> None:
    assert set(langchain_amber.__all__) == {"AmberProvider", "AmberSandbox"}
    assert AmberProvider is langchain_amber.AmberProvider
    assert AmberSandbox is langchain_amber.AmberSandbox
