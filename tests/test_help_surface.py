"""Every working entry point is discoverable from the help a user actually sees."""

import re

from logician import cli


def help_text():
    # argparse wraps the epilog across lines; a user reads it as one sentence.
    return re.sub(r"\s+", " ", cli.parser().format_help())


def test_help_lists_every_subcommand():
    text = help_text()
    for command in ("agent", "connection", "eval", "gc", "doctor", "trace", "mcp", "jobs", "snapcompact"):
        assert f"logician {command}" in text, command


def test_help_shows_how_to_inspect_background_jobs():
    # README.md documents this form; the epilog is the only place a shell user looks.
    assert "logician jobs --session SESSION_ID" in help_text()
