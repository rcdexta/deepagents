# langchain-amber

[![PyPI - Version](https://img.shields.io/pypi/v/langchain-amber?label=%20)](https://pypi.org/project/langchain-amber/#history)
[![PyPI - License](https://img.shields.io/pypi/l/langchain-amber)](https://opensource.org/licenses/MIT)

Amber sandbox integration for Deep Agents.

## Quick install

```bash
uv add langchain-amber
```

```python
from langchain_amber import AmberProvider

provider = AmberProvider()
sandbox = provider.get_or_create()
try:
    result = sandbox.execute("echo hello")
    print(result.output)
finally:
    try:
        provider.delete(sandbox_id=sandbox.id)
    finally:
        provider.close()
```

`AmberProvider` reads `DEEPAGENTS_CODE_AMBER_API_KEY` before
`AMBER_API_KEY`. When neither is set, the Amber SDK uses the credential
created by `amber login`.

New sandboxes use public networking by default. Pass `network="none"` for no
public network. Trusted host allowlists fail closed until Amber SDK support is
available.

## Releases and versioning

See the [changelog](https://github.com/langchain-ai/deepagents/blob/main/libs/partners/amber/CHANGELOG.md)
for release history.

See the LangChain [release policy](https://docs.langchain.com/oss/python/release-policy)
and [versioning policy](https://docs.langchain.com/oss/python/versioning).
