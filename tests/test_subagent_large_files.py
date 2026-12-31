"""Subagents can read any part of a large file, and are told when they cannot see the rest."""

from types import SimpleNamespace

from logician.subagents import Workspace


def reader(root):
    return Workspace(SimpleNamespace(workspace=root, state_dir=None, config_path=None, mcp_config=None))


def test_lines_past_the_first_megabyte_are_readable(tmp_path):
    (tmp_path / "big.txt").write_text("".join(f"line {number} {'x' * 90}\n" for number in range(1, 20_001)))
    files = reader(tmp_path)
    middle = files.inspect("read_file", {"path": "big.txt", "start_line": 15_000})
    assert middle["output"].startswith("15000: line 15000 ")
    assert middle["truncated"]
    end = files.inspect("read_file", {"path": "big.txt", "start_line": 19_999})
    assert [row.split()[2] for row in end["output"].splitlines()] == ["19999", "20000"]
    assert not end["truncated"]


def test_a_file_beyond_the_read_budget_is_marked_truncated(tmp_path):
    with (tmp_path / "huge.txt").open("wb") as stream:
        stream.write(b"first\n" + b"x" * 80 + b"\n")
        stream.seek(17 * 1024 * 1024)
        stream.write(b"end\n")
    (tmp_path / "huge.txt").write_bytes((tmp_path / "huge.txt").read_bytes().replace(b"\0", b"\n"))
    result = reader(tmp_path).inspect("read_file", {"path": "huge.txt", "start_line": 17 * 1024 * 1024})
    assert result == {"output": "", "truncated": True}
