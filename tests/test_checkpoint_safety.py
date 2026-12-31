"""Exercise workspace recovery against ignore changes and damaged checkpoint metadata."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

from logician.cleanup import main as cleanup
from logician.commands import UserCommands
from logician.review import Review


@pytest.fixture
def review(tmp_path):
    workspace = tmp_path / "work"
    workspace.mkdir()
    return Review(workspace, tmp_path / "state", "session")


def complete(review, content, name="notes"):
    task = review.start(content)
    (review.workspace / name).write_text(content)
    review.finish(task)
    return review.directory / (task["id"] + ".json")


@pytest.mark.parametrize("use_git", [True, False])
@pytest.mark.parametrize("rule", ["notes", "cache/"])
def test_undo_never_deletes_newly_visible_work(tmp_path, use_git, rule):
    workspace = tmp_path / "project"
    workspace.mkdir()
    if use_git:
        subprocess.run(["git", "init", "-q", str(workspace)], check=True)
    review = Review(workspace, tmp_path / "state", "session")
    nested = workspace / "nested"
    nested.mkdir()
    ignore = nested / ".gitignore"
    ignore.write_text(rule + "\n")
    path = nested / rule if rule == "notes" else nested / "cache" / "notes"
    path.parent.mkdir(exist_ok=True)
    path.write_text("untouched")
    task = review.start()
    assert path.relative_to(workspace).as_posix() not in task["before"]["files"]
    ignore.write_text("")
    extra = workspace / "extra"
    extra.write_text("added")
    review.finish(task)
    assert "Unverified" in review.diff()
    with pytest.raises(ValueError, match="Undo refused.*notes"):
        review.undo()
    assert path.read_text() == "untouched"
    assert ignore.read_text() == ""
    assert extra.read_text() == "added"
    assert not review.history()[0]["undone"]


def test_force_adding_ignored_file_preserves_work_and_index(tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    git = ["git", "-C", str(workspace)]
    subprocess.run([*git, "init", "-q"], check=True)
    review = Review(workspace, tmp_path / "state", "session")
    (workspace / ".gitignore").write_text("notes\n")
    notes = workspace / "notes"
    notes.write_text("existing")
    task = review.start()
    subprocess.run([*git, "add", "-f", "notes"], check=True)
    review.finish(task)
    index = workspace / ".git" / "index"
    staged = index.read_bytes()
    with pytest.raises(ValueError, match="Undo refused.*notes"):
        review.undo()
    assert notes.read_text() == "existing" and index.read_bytes() == staged


def test_newly_hidden_work_is_not_shown_as_deleted(review):
    notes = review.workspace / "notes"
    notes.write_text("existing")
    complete(review, "notes\n", ".gitignore")
    assert "Unverified" in review.diff() and "-existing" not in review.diff()
    with pytest.raises(ValueError, match="Undo refused.*notes"):
        review.undo()
    assert notes.read_text() == "existing"


def test_unrelated_ignored_tree_does_not_block_new_file_undo(review):
    (review.workspace / ".gitignore").write_text("cache/\n")
    cache = review.workspace / "cache"
    cache.mkdir()
    for n in range(100):
        (cache / f"private-{n}").touch()
    saved = complete(review, "created")
    assert "private-" not in saved.read_text()
    assert review.undo() == ["notes"]
    assert len(list(cache.iterdir())) == 100


@pytest.mark.parametrize("script", [
    "raise SystemExit(1)",
    "import sys; sys.stderr.write('unreadable directory')",
    "print('partial output')",
])
def test_failed_or_partial_git_scan_returns_unknown(review, monkeypatch, script):
    monkeypatch.setattr(review, "_git_command", lambda: [sys.executable, "-c", script])
    assert review._ignored_paths() is None


@pytest.mark.parametrize("reason", ["legacy", "failure", "overflow"])
def test_unconfirmed_additions_block_undo(review, monkeypatch, reason):
    if reason == "failure":
        monkeypatch.setattr(review, "_ignored_paths", lambda: None)
    if reason == "overflow":
        monkeypatch.setattr("logician.review.IGNORED_LIMIT", 2)
        (review.workspace / ".gitignore").write_text("hidden\n")
        (review.workspace / "hidden").touch()
    path = complete(review, "created")
    if reason == "legacy":
        record = json.loads(path.read_text())
        record.pop("unverified", None)
        path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Undo refused.*notes"):
        review.undo()
    assert (review.workspace / "notes").read_text() == "created"


def test_legacy_modifications_and_deletions_still_restore_without_current(review):
    notes = review.workspace / "notes"
    removed = review.workspace / "removed"
    notes.write_text("original")
    removed.write_text("restore")
    task = review.start()
    notes.write_text("changed")
    removed.unlink()
    review.finish(task)
    task.pop("unverified")
    (review.directory / (task["id"] + ".json")).write_text(json.dumps(task))
    (review.directory / "current.json").unlink()
    assert review.undo() == ["notes", "removed"]
    assert notes.read_text() == "original"
    assert removed.read_text() == "restore"


@pytest.mark.parametrize("bad", ["{", "null", '{"id":"invalid"}'])
def test_corrupt_current_cannot_advance_undo_twice(review, bad):
    first = complete(review, "first")
    second = complete(review, "second")
    current = review.directory / "current.json"
    valid = current.read_bytes()
    current.write_text(bad)
    original = first.read_bytes(), second.read_bytes()
    for _ in range(2):
        with pytest.raises(ValueError, match="current.json"):
            review.undo()
        assert (review.workspace / "notes").read_text() == "second"
        assert (first.read_bytes(), second.read_bytes()) == original
    current.write_bytes(valid)
    assert review.undo() == ["notes"]
    assert (review.workspace / "notes").read_text() == "first"


@pytest.mark.parametrize("apply", ["--dry-run", "--apply"])
@pytest.mark.parametrize("record", ["task", "current", "legacy"])
@pytest.mark.parametrize("bad", ["{", "invalid_entry"])
def test_gc_validates_expired_records_before_deleting(review, apply, record, bad, capsys):
    path = complete(review, "old")
    if record == "current":
        path = review.directory / "current.json"
    elif record == "legacy":
        review.legacy_directory.mkdir()
        path = path.rename(review.legacy_directory / path.name)
    if bad == "invalid_entry":
        data = json.loads(path.read_text())
        data["after"]["files"]["notes"]["kind"] = "unknown"
        bad = json.dumps(data)
    path.write_text(bad)
    for item in review.root.rglob("*.json"):
        os.utime(item, (1, 1))

    def contents():
        return {p: p.read_bytes() for p in review.root.rglob("*") if p.is_file()}

    before = contents()
    with pytest.raises(SystemExit) as error:
        cleanup([apply], review.root.parent)
    assert error.value.code == 2 and str(path) in capsys.readouterr().err
    assert contents() == before


def test_task_and_command_diffs_agree(review, tmp_path):
    workspace = review.workspace
    (workspace / "replace").write_text("before")
    (workspace / "newline").write_text("line")
    (workspace / "gone").touch()
    (workspace / "mode").write_text("same")
    (workspace / "mode").chmod(0o600)
    task = review.start()
    (workspace / "replace").write_text("after")
    (workspace / "newline").write_text("line\n")
    (workspace / "gone").unlink()
    (workspace / "empty").touch()
    (workspace / "mode").chmod(0o700)
    (workspace / "binary").write_bytes(b"a\0b")
    review.finish(task)
    diff = review.diff()
    assert "-before\n\\ No newline at end of file\n+after\n" in diff
    assert "Binary change: binary" in diff and "\0" not in diff
    assert "Added empty file: empty" in diff and "Deleted empty file: gone" in diff
    assert "Mode/type change: mode" in diff
    changes = review.file_changes(task["before"], task["after"], tmp_path / "diffs")
    assert len(changes) == 6
    assert all(Path(item["diff_path"]).read_text() in diff for item in changes)


@pytest.mark.parametrize("bad", ["{", "[]", '{"before":{},"after":{}}'])
async def test_damaged_task_allows_read_only_review_with_warning(review, bad, capsys):
    first = complete(review, "one")
    second = complete(review, "two")
    # Force a prefix collision with a damaged task, independently of random IDs.
    broken = review.directory / (first.stem[:12] + "0" * 20 + ".json")
    broken.write_text(bad)
    commands = UserCommands(SimpleNamespace(review=review),
                            SimpleNamespace(console=Console(width=240)), None)
    await commands.execute("/diff list")
    out = capsys.readouterr().out
    assert first.stem in out and second.stem in out and out.count(broken.name) == 1
    for task, content in [(first, "+one"), (second, "+two")]:
        diff = review.diff(task.stem)
        assert content in diff and diff.count(broken.name) == 1
    with pytest.raises(ValueError, match="ambiguous|Unreadable"):
        review.diff(first.stem[:12])
    with pytest.raises(ValueError, match="Unreadable"):
        review.diff(broken.stem)
    with pytest.raises(ValueError, match="Unreadable"):
        review.diff()
    for task_id in [None, second.stem]:
        with pytest.raises(ValueError, match="Unreadable"):
            review.undo(task_id)
    assert (review.workspace / "notes").read_text() == "two"
    assert not json.loads(second.read_text())["undone"]
