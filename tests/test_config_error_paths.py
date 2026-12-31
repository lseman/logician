"""Unreadable settings and server files are named in the error."""

import re

import pytest

from logician.config import Settings
from logician.mcp import load_servers


@pytest.mark.parametrize(("raw", "position"), [
    (b'{"mcpServers": {},\n oops}', ":2:2: "),
    (b'{"mcpServers": "caf\xe9"}', ": "),
    (b'{"mcpServers": {"local": {}}}', ": "),
])
def test_mcp_errors_name_the_file(tmp_path, raw, position):
    path = tmp_path / "mcp.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="^" + re.escape(str(path) + position)):
        load_servers(path)


def test_settings_encoding_error_names_the_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_bytes(b'{"model": "caf\xe9"}')
    with pytest.raises(ValueError, match="^" + re.escape(f"{path}: ")):
        Settings(path).read()
