"""A package's own command wins over the repository's when working inside the package."""

import subprocess

from logician import usercommands


def test_nearest_project_command_wins(tmp_path):
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)
    package = tmp_path / "package"
    for base, names in ((tmp_path, ("test", "ship")), (package, ("test",))):
        directory = base / ".logician" / "commands"
        directory.mkdir(parents=True)
        for name in names:
            (directory / f"{name}.md").write_text(f"{name} from {base.name}")
    assert usercommands.expand("/test", package) == "test from package"
    assert usercommands.expand("/ship", package) == f"ship from {tmp_path.name}"
    assert usercommands.expand("/test", tmp_path) == f"test from {tmp_path.name}"
