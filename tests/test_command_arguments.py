"""Arguments typed on the lines after a slash command."""

import pytest

from logician import usercommands


@pytest.mark.parametrize("separator", ["\n", "\n\n", " ", "\t", " \n"])
def test_arguments_may_start_on_a_new_line(tmp_path, separator):
    directory = tmp_path / ".logician" / "commands"
    directory.mkdir(parents=True)
    (directory / "deploy.md").write_text("Deploy: $ARGUMENTS")
    text = f"/deploy{separator}staging\n  then verify\n"
    assert usercommands.expand(text, tmp_path) == "Deploy: staging\n  then verify"


def test_paths_and_blank_input_are_not_commands(tmp_path):
    for text in ("", "  \n", "/", "/usr/bin\nis missing", "text\n/review"):
        assert usercommands.expand(text, tmp_path) is None
