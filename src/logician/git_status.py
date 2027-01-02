"""Workspace git state for the status bar: the branch and the added/removed line counts."""

import subprocess

TIMEOUT = 5
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def summary(workspace):
    """(branch, added, removed, untracked) for the repository containing workspace, or None outside one.

    The line counts come from the diff against HEAD, so they cover staged and unstaged
    changes to tracked files; binary files contribute nothing. Untracked files are
    counted separately because they have no diff. A repository without commits diffs
    against the empty tree. A detached HEAD reports its short commit hash.
    """
    def git(*args):
        return subprocess.run(["git", "-C", str(workspace), *args], capture_output=True,
                              text=True, timeout=TIMEOUT, check=False)

    try:
        status = git("status", "--porcelain")
        if status.returncode:
            return None
        head = git("rev-parse", "--verify", "-q", "HEAD")
        base = "HEAD" if head.returncode == 0 else EMPTY_TREE
        diff = git("diff", "--numstat", base)
        added = removed = 0
        if diff.returncode == 0:
            for line in diff.stdout.splitlines():
                fields = line.split("\t", 2)
                if len(fields) == 3 and fields[0].isdigit() and fields[1].isdigit():
                    added += int(fields[0])
                    removed += int(fields[1])
        branch = git("symbolic-ref", "--short", "HEAD")
        if branch.returncode == 0:
            label = branch.stdout.strip()
        else:
            short = git("rev-parse", "--short", "HEAD")
            label = short.stdout.strip() if short.returncode == 0 and short.stdout.strip() else "detached"
        untracked = sum(1 for line in status.stdout.splitlines() if line.startswith("??"))
        return label, added, removed, untracked
    except (OSError, subprocess.SubprocessError):
        return None
