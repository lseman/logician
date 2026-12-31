import shlex
import sys
from pathlib import Path

import pytest

from logician.shell import Shell


@pytest.mark.parametrize("marker", ["é", "漢", "🐍"])
async def test_preview_omits_whole_utf8_characters_at_both_cuts(tmp_path, marker):
    # Both byte limits land inside the marker, even for a four-byte character.
    prefix = b"a" * 4095
    suffix = b"z" * 12287
    middle = (marker * 100).encode()
    raw = prefix + middle + suffix
    command = shlex.join([sys.executable, "-c", f"import sys; sys.stdout.buffer.write({raw!r})"])
    shell = Shell(tmp_path, lambda *a, **kw: None, output_dir=tmp_path)
    result = await shell.execute({"command": command})

    assert result["truncated"]
    assert Path(result["output_path"]).read_bytes() == raw
    head, notice, tail = result["output"].split("\n")
    assert head == prefix.decode()
    assert tail == suffix.decode()
    assert f"{len(middle)} bytes omitted" in notice
