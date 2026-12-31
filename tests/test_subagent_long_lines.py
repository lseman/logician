"""A clipped line says it was clipped, and a search result always shows what it matched."""

from types import SimpleNamespace

import pytest

from logician.subagents import Workspace


def reader(root):
    return Workspace(SimpleNamespace(workspace=root, state_dir=None, config_path=None, mcp_config=None))


@pytest.mark.parametrize("before,after", [(0, 5000), (700, 0), (5000, 5000)])
def test_search_shows_the_match_in_a_long_line(tmp_path, before, after):
    (tmp_path / "min.js").write_text("a" * before + "NEEDLE" + "b" * after + "\n")
    result = reader(tmp_path).inspect("search_text", {"path": ".", "query": "NEEDLE"})
    assert result["output"].startswith("min.js:1: ")
    assert "NEEDLE" in result["output"]
    assert len(result["output"]) < 700
    assert result["truncated"]


def test_reading_reports_a_clipped_line_but_not_a_whole_one(tmp_path):
    (tmp_path / "long.txt").write_text("c" * 601 + "\n")
    (tmp_path / "fits.txt").write_text("c" * 600 + "\n")
    files = reader(tmp_path)
    clipped = files.inspect("read_file", {"path": "long.txt"})
    assert clipped["truncated"] and clipped["output"].endswith("…")
    assert files.inspect("read_file", {"path": "fits.txt"}) == {"output": "1: " + "c" * 600, "truncated": False}
