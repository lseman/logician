import json
import os
import sqlite3
from unittest.mock import patch

import pytest

from logician import session_index
from logician.session import Session


def save(root, text, workspace=None):
    session = Session(root, workspace or root)
    session.append([{"role": "user", "content": text}, {"role": "assistant", "content": "reply"}])
    session.close()
    return session


def test_only_changed_journals_are_read(tmp_path):
    first, other = save(tmp_path, "original"), save(tmp_path, "other")
    assert len(Session.list(tmp_path, tmp_path)) == 2
    with patch.object(session_index, "_summary", wraps=session_index._summary) as read:
        assert Session.latest(tmp_path, tmp_path) == other.id
        read.assert_not_called()
        session = Session(tmp_path, tmp_path, first.id)
        session.rename("new title")
        session.close()
        assert Session.list(tmp_path, tmp_path)[0]["name"] == "new title"
        read.assert_called_once_with(first.path, str(tmp_path))
        assert Session.latest(tmp_path, tmp_path) == other.id
        other.path.with_suffix(".trash").touch()
        assert [i["id"] for i in Session.list(tmp_path, tmp_path)] == [first.id]
        assert [i["id"] for i in Session.catalog(tmp_path, tmp_path, trash=True)] == [other.id]
        other.path.unlink()
        assert not list(Session.catalog(tmp_path, tmp_path, trash=True))
        assert read.call_count == 1


def test_same_size_replacement_and_truncated_tail(tmp_path):
    session = save(tmp_path, "before")
    assert Session.list(tmp_path, tmp_path)[0]["name"] == "before"
    original = session.path.stat()
    replacement = tmp_path / "replacement"
    replacement.write_bytes(session.path.read_bytes().replace(b"before", b"after!"))
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(session.path)
    assert Session.list(tmp_path, tmp_path)[0]["name"] == "after!"
    with session.path.open("ab") as stream:
        stream.write(b'{"type":"metadata","name":"uncommitted"}')
    assert Session.list(tmp_path, tmp_path)[0]["name"] == "after!"
    with session.path.open("ab") as stream:
        stream.write(b"\n")
    assert Session.list(tmp_path, tmp_path)[0]["name"] == "uncommitted"


def test_workspace_filter_and_lazy_search(tmp_path):
    first = save(tmp_path, "first")
    second = save(tmp_path, "other", tmp_path / "other")
    with first.path.open("a") as stream:
        stream.write(json.dumps({"type": "messages", "at": "2026", "messages": [
            {"role": "tool", "content": "unusual tool output"}]}) + "\n")
    with patch("logician.session.records", side_effect=AssertionError("eager search")):
        item, = Session.catalog(tmp_path, tmp_path, previews=True)
        assert item["user"] == "first" and item["assistant"] == "reply"
        assert "search" not in item
    assert Session.list(tmp_path, tmp_path / "other")[0]["id"] == second.id
    assert Session.list(tmp_path, tmp_path, "UNUSUAL")[0]["id"] == first.id
    assert len(Session.list(tmp_path, None)) == 2
    index = tmp_path / "sessions" / ".catalog-v1.sqlite3"
    assert index.stat().st_mode & 0o077 == 0
    assert b"unusual tool output" not in index.read_bytes()


def test_unavailable_index_does_not_hide_sessions(tmp_path):
    session = save(tmp_path, "goal")
    index = tmp_path / "sessions" / ".catalog-v1.sqlite3"
    index.write_bytes(b"not a database")
    assert Session.latest(tmp_path, tmp_path) == session.id
    index.unlink()
    assert Session.latest(tmp_path, tmp_path) == session.id
    db = sqlite3.connect(index)
    try:
        db.execute("BEGIN EXCLUSIVE")
        assert Session.latest(tmp_path, tmp_path) == session.id
    finally:
        db.close()


def test_damaged_cached_row_is_repaired_from_journal(tmp_path):
    saved = save(tmp_path, "goal")
    assert Session.latest(tmp_path, tmp_path) == saved.id
    db = sqlite3.connect(tmp_path / "sessions" / ".catalog-v1.sqlite3")
    try:
        db.execute("UPDATE sessions SET summary = 'not json'")
        db.commit()
        assert Session.latest(tmp_path, tmp_path) == saved.id
        assert json.loads(db.execute("SELECT summary FROM sessions").fetchone()[0])["name"] == "goal"
    finally:
        db.close()


def test_invalid_timestamps_do_not_hide_healthy_sessions(tmp_path):
    healthy = save(tmp_path, "healthy")
    damaged = {}
    for timestamp in (None, 42):
        path = save(tmp_path, "damaged").path
        with path.open("a") as stream:
            print(json.dumps({"type": "messages", "at": timestamp, "messages": []}), file=stream)
        damaged[path] = path.read_bytes()

    for _ in range(2):
        assert Session.latest(tmp_path, tmp_path) == healthy.id
        assert [item["id"] for item in Session.list(tmp_path, tmp_path)] == [healthy.id]
    healthy.path.unlink()
    assert Session.list(tmp_path, tmp_path) == []
    assert all(path.read_bytes() == data for path, data in damaged.items())


def test_invalid_activity_cannot_win_continuation(tmp_path):
    healthy = save(tmp_path, "healthy")
    damaged = save(tmp_path, "damaged")
    with damaged.path.open("a") as stream:
        print(json.dumps({"type": "messages", "at": "zzz", "messages": []}), file=stream)
    original = damaged.path.read_bytes()
    for _ in range(2):
        assert Session.latest(tmp_path, tmp_path) == healthy.id
    assert damaged.path.read_bytes() == original
    healthy.path.unlink()
    with pytest.raises(ValueError, match="No previous conversation"):
        Session.latest(tmp_path, tmp_path)


def test_bad_cached_activity_is_rebuilt(tmp_path):
    first = save(tmp_path, "first")
    latest = save(tmp_path, "latest")
    assert Session.latest(tmp_path, tmp_path) == latest.id
    db = sqlite3.connect(tmp_path / "sessions" / ".catalog-v1.sqlite3")
    try:
        query = "SELECT summary FROM sessions WHERE id = ?"
        summary = json.loads(db.execute(query, (first.id,)).fetchone()[0])
        summary["activity"] = "zzz"
        db.execute("UPDATE sessions SET summary = ? WHERE id = ?", (json.dumps(summary), first.id))
        db.commit()
        assert Session.latest(tmp_path, tmp_path) == latest.id
        assert json.loads(db.execute(query, (first.id,)).fetchone()[0])["activity"] != "zzz"
    finally:
        db.close()
