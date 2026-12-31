"""Findings cite file:line, so numbers must match other tools."""

from types import SimpleNamespace

import pytest

from logician.subagents import Workspace


@pytest.fixture
def reader(tmp_path):
    config = SimpleNamespace(workspace=tmp_path, state_dir=tmp_path / ".state", config_path=None, mcp_config=None)
    return Workspace(config).inspect


def test_only_newlines_advance_line_numbers(tmp_path, reader):
    (tmp_path / "a.py").write_bytes("one\n\x0ctwo\nx = '\u2028\x85'\nTARGET\n".encode())
    assert reader("search_text", {"path": ".", "query": "TARGET"})["output"] == "a.py:4: TARGET"
    assert reader("read_file", {"path": "a.py", "start_line": 4})["output"] == "4: TARGET"


def test_line_endings_and_empty_files(tmp_path, reader):
    (tmp_path / "crlf.txt").write_bytes(b"one\r\n\r\ntwo")
    (tmp_path / "blank.txt").write_bytes(b"\n")
    (tmp_path / "empty.txt").write_bytes(b"")
    assert reader("read_file", {"path": "crlf.txt", "start_line": 1})["output"] == "1: one\n2: \n3: two"
    assert reader("read_file", {"path": "blank.txt", "start_line": 1})["output"] == "1: "
    assert reader("read_file", {"path": "empty.txt", "start_line": 1})["output"] == ""
