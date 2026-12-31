"""Disposable session metadata. Journals and trash markers remain authoritative."""

import json
import os
import sqlite3
import stat
from contextlib import closing
from datetime import datetime

from .journal import journal_rows


def _summary(path, workspace):
    with path.open("rb") as stream:
        rows = journal_rows(stream)
        header = next(rows, None)
        if not header:
            return None, None
        owner = header.get("workspace")
        if workspace is not None and owner != workspace:
            return owner, None
        item = {"id": path.stem, "name": path.stem, "activity": "", "updated": header.get("at", "")}
        for record in rows:
            item["updated"] = record.get("at", "")
            if "name" in record:
                item["name"] = record["name"]
            if record.get("type") in {"messages", "context", "reset"}:
                item["activity"] = record["at"]
            for message in record.get("messages", record.get("introduced", [])):
                role = message["role"]
                if role in {"user", "assistant"} and message.get("content"):
                    item[role] = " ".join(str(message["content"])[:800].split())
        # Keep damaged journals browsable without selecting them for automatic continuation.
        if isinstance(item["activity"], str) and not _valid_activity(item["activity"]):
            item["activity"] = ""
        return owner, item


def _read_cache(db):
    db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, stamp TEXT, owner TEXT, summary TEXT)")
    return {key: (stamp, owner, summary) for key, stamp, owner, summary in db.execute(
        "SELECT id, stamp, owner, summary FROM sessions")}


def _decode(summary, key):
    try:
        item = json.loads(summary)
    except (ValueError, TypeError):
        return None
    return _validated(item, key)


def _validated(item, key):
    if not isinstance(item, dict) or item.get("id") != key:
        return None
    if not all(isinstance(item.get(field), str) for field in ("name", "activity", "updated")):
        return None
    if not all(isinstance(item.get(role, ""), str) for role in ("user", "assistant")):
        return None
    return item if _valid_activity(item["activity"]) else None


def _valid_activity(value):
    if not value:
        return True
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _scan(root, workspace, trash, db):
    cache = _read_cache(db) if db is not None else {}
    try:
        with os.scandir(root) as entries:
            files = {entry.name: entry for entry in entries if entry.name.endswith((".jsonl", ".trash"))}
    except OSError:
        return []
    changed, items = [], []
    for name, entry in files.items():
        if not name.endswith(".jsonl"):
            continue
        key = name[:-6]
        previous = cache.pop(key, None)
        if (f"{key}.trash" in files) != trash:
            continue
        try:
            info = entry.stat()
            if not stat.S_ISREG(info.st_mode):
                continue
            stamp = f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"
            if previous and previous[0] == stamp:
                _, owner, summary = previous
                if workspace is not None and owner != workspace:
                    continue
                if summary and (item := _decode(summary, key)):
                    items.append(item)
                    continue
            owner, item = _summary(root / name, workspace)
            if item is not None and _validated(item, key) is None:
                continue
            changed.append((key, stamp, owner, json.dumps(item) if item else None))
            if item:
                items.append(item)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    if db is not None and (changed or cache):
        # Never hold a write lock while scanning journals or waiting for a caller.
        try:
            with db:
                db.executemany("INSERT OR REPLACE INTO sessions VALUES (?, ?, ?, ?)", changed)
                db.executemany("DELETE FROM sessions WHERE id = ?", ((key,) for key in cache))
        except sqlite3.Error:
            pass  # A concurrent writer or full disk does not invalidate the scan.
    return items


def catalog(state_dir, workspace, *, trash=False):
    root = state_dir / "sessions"
    if not root.is_dir():
        return []
    workspace = str(workspace) if workspace is not None else None
    index = root / ".catalog-v1.sqlite3"
    try:
        try:
            index.touch(mode=0o600, exist_ok=False)
        except FileExistsError:
            pass
        # Never follow an index symlink or write previews into a shared file.
        info = index.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            return _scan(root, workspace, trash, None)
        with closing(sqlite3.connect(index, timeout=0.05)) as db:
            return _scan(root, workspace, trash, db)
    except (OSError, sqlite3.Error):
        # A locked, corrupt, or read-only cache must never prevent session access.
        return _scan(root, workspace, trash, None)
