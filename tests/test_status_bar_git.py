"""The status bar shows the workspace's git branch and changed-file count."""

import subprocess

from logician.composer import status_bar
from logician.display import Display
from logician.git_status import summary


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


def repo(tmp_path):
    work = tmp_path / "ws"
    work.mkdir()
    git(work, "init", "-q", "-b", "main")
    git(work, "config", "user.email", "test@test")
    git(work, "config", "user.name", "test")
    (work / "a.txt").write_text("one")
    git(work, "add", "a.txt")
    git(work, "commit", "-qm", "first")
    return work


def test_summary_reads_branch_and_changed_files(tmp_path):
    work = repo(tmp_path)
    assert summary(work) == ("main", 0)
    (work / "a.txt").write_text("two")
    (work / "b.txt").write_text("new")
    assert summary(work) == ("main", 2)
    git(work, "add", "-A")
    assert summary(work) == ("main", 2)


def test_summary_is_none_outside_a_repository(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert summary(plain) is None


def test_status_bar_renders_the_git_detail():
    bar = status_bar("ready", "model", 0, None, None, 0, width=100, git="main · 3 changed")
    text = "".join(part for _, part in bar)
    assert "main · 3 changed" in text


def test_status_bar_drops_the_git_detail_when_narrow():
    bar = status_bar("ready", "model", 0, None, None, 0, width=12, git="main · 3 changed")
    text = "".join(part for _, part in bar)
    assert "changed" not in text


async def test_display_polls_and_labels_the_footer(tmp_path):
    work = repo(tmp_path)
    display = Display(interactive=True)
    display.git_workspace = work
    display.refresh_git(force=True)
    await display._git_task
    assert display.git == ("main", 0)
    assert display.git_label == "main"
    (work / "a.txt").write_text("two")
    display.refresh_git(force=True)
    await display._git_task
    assert display.git_label == "main · 1 changed"


async def test_display_throttles_unforced_refreshes(tmp_path):
    work = repo(tmp_path)
    display = Display(interactive=True)
    display.git_workspace = work
    display.refresh_git(force=True)
    await display._git_task
    task = display._git_task
    display.refresh_git()  # Within the one-second window after the forced poll.
    assert display._git_task is task
