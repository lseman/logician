"""An empty XDG_DATA_HOME means unset, as the XDG specification requires."""

from pathlib import Path

import pytest

from logician import cli, mcp_cli


@pytest.mark.parametrize("value", ["", None])
def test_unset_data_home_uses_the_home_directory(monkeypatch, tmp_path, value):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_DATA_HOME")
    if value is not None:
        monkeypatch.setenv("XDG_DATA_HOME", value)
    expected = tmp_path / ".local/share/logician-python"
    assert cli.default_state_dir() == expected
    assert Path(mcp_cli.parser().parse_args(["list"]).state_dir) == expected


def test_configured_data_home_is_used(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    assert cli.default_state_dir() == tmp_path / "data/logician-python"
