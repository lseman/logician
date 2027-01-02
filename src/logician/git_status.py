"""Workspace git state for the status bar: the branch and the changed-file count."""

import subprocess

TIMEOUT = 5


def summary(workspace):
    """(branch, changed file count) for the repository containing workspace, or None outside one.

    The count covers every porcelain status line: modified, staged, deleted and untracked
    files, one line per file. A detached HEAD reports its short commit hash.
    """
    def git(*args):
        return subprocess.run(["git", "-C", str(workspace), *args], capture_output=True,
                              text=True, timeout=TIMEOUT, check=False)

    try:
        status = git("status", "--porcelain")
        if status.returncode:
            return None
        branch = git("symbolic-ref", "--short", "HEAD")
        if branch.returncode == 0:
            label = branch.stdout.strip()
        else:
            short = git("rev-parse", "--short", "HEAD")
            label = short.stdout.strip() if short.returncode == 0 and short.stdout.strip() else "detached"
        return label, len(status.stdout.splitlines())
    except (OSError, subprocess.SubprocessError):
        return None
