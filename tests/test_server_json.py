"""server.json is the MCP registry's listing; publish.yml sends it on a release."""

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
SERVER = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))


def test_the_version_is_left_for_the_release_to_fill_in():
    """A real version here would be a second one to bump, and would go stale."""
    assert SERVER["version"] == "0.0.0"
    assert [(p["registryType"], p["identifier"], p["version"]) for p in SERVER["packages"]] == [
        ("pypi", "jsonplot", "0.0.0")
    ]


def test_the_readme_claims_the_registry_name():
    """The registry looks for this line in the README on PyPI, and rejects without it."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"<!-- mcp-name: {SERVER['name']} -->" in readme
