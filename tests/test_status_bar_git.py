"""The status bar shows the workspace's git branch and colored +/- line counts."""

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
    (work / "a.txt").write_text("one\n")
    git(work, "add", "a.txt")
    git(work, "commit", "-qm", "first")
    return work


def test_summary_counts_added_and_removed_lines(tmp_path):
    work = repo(tmp_path)
    assert summary(work) == ("main", 0, 0, 0)
    (work / "a.txt").write_text("two\nthree\n")  # one line changed, one added
    assert summary(work) == ("main", 2, 1, 0)
    (work / "b.txt").write_text("new\n")
    assert summary(work) == ("main", 2, 1, 1)  # b.txt is untracked, not in the diff
    git(work, "add", "-A")
    assert summary(work) == ("main", 3, 1, 0)


def test_summary_counts_staged_changes_against_head(tmp_path):
    work = repo(tmp_path)
    (work / "a.txt").write_text("changed\n")
    git(work, "add", "a.txt")
    assert summary(work) == ("main", 1, 1, 0)


def test_summary_works_without_commits(tmp_path):
    work = tmp_path / "ws"
    work.mkdir()
    git(work, "init", "-q", "-b", "main")
    (work / "a.txt").write_text("one\ntwo\n")
    git(work, "add", "a.txt")
    assert summary(work) == ("main", 2, 0, 0)


def test_summary_is_none_outside_a_repository(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert summary(plain) is None


def test_status_bar_renders_colored_fragments():
    fragments = [("class:status-muted", "main"), ("class:status-added", " +300"),
                 ("class:status-removed", " -200")]
    bar = status_bar("ready", "model", 0, None, None, 0, width=100, git=fragments)
    text = "".join(part for _, part in bar)
    assert "main +300 -200" in text
    assert ("class:status-added", " +300") in bar and ("class:status-removed", " -200") in bar


def test_status_bar_drops_the_git_detail_when_narrow():
    fragments = [("class:status-muted", "main"), ("class:status-added", " +300")]
    bar = status_bar("ready", "model", 0, None, None, 0, width=12, git=fragments)
    text = "".join(part for _, part in bar)
    assert "+300" not in text


async def test_display_polls_and_labels_the_footer(tmp_path):
    work = repo(tmp_path)
    display = Display(interactive=True)
    display.git_workspace = work
    display.refresh_git(force=True)
    await display._git_task
    assert display.git == ("main", 0, 0, 0)
    assert display.git_fragments == [("class:status-muted", "main")]
    (work / "a.txt").write_text("two\nthree\n")
    display.refresh_git(force=True)
    await display._git_task
    assert display.git_fragments == [("class:status-muted", "main"), ("class:status-added", " +2"),
                                     ("class:status-removed", " -1")]


async def test_display_throttles_unforced_refreshes(tmp_path):
    work = repo(tmp_path)
    display = Display(interactive=True)
    display.git_workspace = work
    display.refresh_git(force=True)
    await display._git_task
    task = display._git_task
    display.refresh_git()  # Within the one-second window after the forced poll.
    assert display._git_task is task
