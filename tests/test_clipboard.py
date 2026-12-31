"""Copying through an installed clipboard program, using stand-ins rather than the real clipboard."""

import pytest

from logician.commands import copy_text


@pytest.fixture
def program(tmp_path, monkeypatch):
    def install(body):
        path = tmp_path / "wl-copy"
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)
        monkeypatch.setenv("WAYLAND_DISPLAY", "test")
        monkeypatch.setattr("logician.commands.shutil.which",
                            lambda name: str(path) if name == "wl-copy" else None)
        monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    return install


async def test_a_program_that_serves_the_clipboard_from_the_background_succeeds(tmp_path, program):
    # Like wl-copy: the parent exits at once and its child keeps only stderr.
    program(f'cat > "{tmp_path}/copied"\nsleep 5 </dev/null >/dev/null &\n')
    assert await copy_text("héllo", None) == "Copied to clipboard."
    assert (tmp_path / "copied").read_text() == "héllo"


async def test_a_failing_program_reports_its_message(program):
    program("cat >/dev/null\necho 'no compositor' >&2\nexit 1\n")
    with pytest.raises(ValueError, match="Clipboard program failed: no compositor"):
        await copy_text("text", None)
