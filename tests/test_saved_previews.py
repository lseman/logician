from logician.background import tail
from logician.display import tool_result_view
from logician.file_diff import _read_diff


def test_log_tails_start_on_whole_characters(tmp_path):
    path = tmp_path / "log"
    path.write_bytes("漢".encode() * 333334)
    assert tail(path) == (1000002, "漢" * (16384 // 3))
    view = tool_result_view({"output_path": str(path)}, expanded=True)
    assert "漢" * (1000000 // 3) in [part.plain for part in view.renderables]


def test_diff_prefix_ends_on_whole_character(tmp_path):
    path = tmp_path / "diff"
    path.write_bytes(b"x" * 65535 + "é".encode())
    assert _read_diff(path).splitlines()[0] == "x" * 65535
    path.write_bytes(b"bad\xff")
    assert _read_diff(path) == "bad�"
