"""Prompts from pipes and arguments that are not valid UTF-8."""

import io
import sys

import pytest

from logician import cli


@pytest.fixture
def prompt(monkeypatch):
    received = []

    async def run(args, _display):
        received.append(args.prompt)

    monkeypatch.setattr(cli, "run", run)

    def start(*argv, stdin=b""):
        monkeypatch.setattr(sys, "argv", ["logician", *argv])
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(stdin), encoding="utf-8"))
        cli.main()
        return received.pop()

    return start


def test_piped_prompt_keeps_text_around_invalid_bytes(prompt):
    assert prompt("-p", "-", stdin=b"-caf\xe9\n+caf\xc3\xa9\n") == "-caf\ufffd\n+caf\u00e9\n"


def test_argument_prompt_replaces_invalid_bytes(prompt):
    # Python exposes the undecodable byte 0xe9 as the surrogate U+DCE9.
    assert prompt("-p", "caf\udce9 ok") == "caf\ufffd ok"
    assert prompt("caf\u00e9 \U0001f600") == "caf\u00e9 \U0001f600"
