"""Command descriptions use the same front matter rules as skills."""

import pytest

from logician import usercommands


@pytest.mark.parametrize(("source", "expected"), [
    ('"Deploy: the site"', "Deploy: the site"),
    ("'Ship the team''s work'", "Ship the team's work"),
    (">\n  Deploy the site\n  and verify it", "Deploy the site and verify it"),
    ("Deploy the site", "Deploy the site"),
])
def test_description_forms(tmp_path, source, expected):
    directory = tmp_path / ".logician" / "commands"
    directory.mkdir(parents=True)
    (directory / "go.md").write_text(f"---\ndescription: {source}\n---\nBody\n")
    assert usercommands.menu(tmp_path)["/go"] == expected
