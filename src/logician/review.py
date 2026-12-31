"""Shared per-workspace snapshots; undo restores only files unchanged since task completion."""

import difflib
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4

FILE_LIMIT = 2 * 1024 * 1024
TOTAL_LIMIT = 32 * 1024 * 1024
IGNORED_LIMIT = 1024 * 1024  # Bytes of NUL-separated names, only held during the task.
CACHES = {".git", ".gitnexus", ".codegraph", ".venv", "venv", "node_modules",
          "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}


def _names(value):
    return isinstance(value, list) and all(isinstance(name, str) for name in value)


def _validate_snapshot(snapshot):
    if not _names(snapshot["skipped"]):
        raise ValueError("Invalid skipped paths")
    for entry in snapshot["files"].values():
        if type(entry["mode"]) is not int or not 0 <= entry["mode"] <= 0o7777:
            raise ValueError("Invalid mode")
        if entry["kind"] == "file":
            if not re.fullmatch(r"[0-9a-f]{64}", entry["hash"]):
                raise ValueError("Invalid object ID")
        elif (entry["kind"] != "symlink" or not isinstance(entry["target"], str)
              or not entry["target"] or "\0" in entry["target"]):
            raise ValueError("Invalid checkpoint entry")


def read_checkpoint(path):
    """Use the same integrity checks for review, restoration and collection."""
    try:
        item = json.loads(path.read_text())
        if not re.fullmatch(r"[0-9a-f]{32}", item["id"]) or (
            path.name != "current.json" and path.stem != item["id"]
        ):
            raise ValueError("Invalid checkpoint ID")
        if (type(item["undone"]) is not bool or type(item.get("started", 0)) is not int
                or type(item.get("overlap", False)) is not bool
                or not isinstance(item.get("workspace", ""), str)
                or not isinstance(item.get("title", ""), str)
                or not _names(item.get("unverified", []))):
            raise ValueError("Invalid checkpoint metadata")
        _validate_snapshot(item["before"])
        if item["after"] is not None:
            _validate_snapshot(item["after"])
        return item
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise ValueError(f"Unreadable checkpoint {path}") from error


@contextmanager
def store_lock(root, *, exclusive=False):
    """Share the snapshot store between tasks, or claim it to delete unused files."""
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / "store.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB if exclusive else fcntl.LOCK_SH)
        yield


class Review:
    def __init__(self, workspace, state_dir, session_id, *, exclude=()):
        self.workspace = workspace.resolve()
        self.session_id = session_id
        self._leases = {}
        self._stores = {}
        self._ignored = {}
        self.root = state_dir / "checkpoints"
        key = hashlib.sha256(os.fsencode(self.workspace)).hexdigest()[:24]
        self.directory = state_dir / "checkpoints" / "workspaces" / key
        self.legacy_directory = state_dir / "checkpoints" / session_id
        self.objects = state_dir / "checkpoints" / "objects"
        self.excluded = [state_dir / name for name in ("sessions", "checkpoints", "mcp-logs", "attachments", "traces")]
        self.excluded.extend(state_dir / name for name in ("input-history", "config.json", "config.json.lock", "mcp.json"))
        for path in exclude:
            if path:
                resolved = Path(path).resolve()
                self.excluded.extend((resolved, resolved.with_name(resolved.name + ".lock")))
        self.available = bool(shutil.which("git")) and self.workspace != Path.home().resolve()
        try:
            result = subprocess.run(
                ["git", "-c", "core.fsmonitor=false", "-C", str(workspace), "rev-parse", "--show-toplevel"],
                capture_output=True, check=False,
            )
            self.in_git = result.returncode == 0
        except OSError:
            self.in_git = False

    def _path(self, name):
        relative = Path(name)
        if relative.is_absolute() or not relative.parts or ".." in relative.parts or ".git" in relative.parts:
            raise ValueError(f"Unsafe checkpoint path: {name}")
        if any(part in CACHES for part in relative.parts):
            raise ValueError("Generated state is excluded from checkpoints")
        path = self.workspace / relative
        parent = path.parent
        while parent != self.workspace:
            if parent.is_symlink():
                raise ValueError(f"Symlink parent cannot be restored: {name}")
            parent = parent.parent
        if any(path == excluded or excluded in path.parents for excluded in self.excluded):
            raise ValueError("Runtime state is excluded from checkpoints")
        return path

    def _entry(self, path, *, remaining=None):
        if not path.exists() and not path.is_symlink():
            return None
        info = path.lstat()
        mode = stat.S_IMODE(info.st_mode)
        if stat.S_ISLNK(info.st_mode):
            return {"kind": "symlink", "target": os.readlink(path), "mode": mode}
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Only regular files and symlinks are checkpointed")
        limit = FILE_LIMIT if remaining is None else min(FILE_LIMIT, remaining)
        if info.st_size > limit:
            raise ValueError("File exceeds checkpoint limit")
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("File grew beyond checkpoint limit")
        digest = hashlib.sha256(data).hexdigest()
        if remaining is not None:
            self.objects.mkdir(parents=True, exist_ok=True, mode=0o700)
            target = self.objects / digest
            if not target.exists():
                with target.open("xb") as output:
                    output.write(data)
        return {"kind": "file", "hash": digest, "mode": mode, "size": len(data)}

    def _git_command(self):
        if self.in_git:
            command = ["git", "-c", "core.fsmonitor=false", "-C", str(self.workspace)]
        else:
            # A private repository makes Git's ignore rules available in ordinary folders.
            # The user's workspace and Git index are never initialized or changed.
            repository = self.directory / "repository.git"
            if not repository.exists():
                repository.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                subprocess.run(["git", "init", "--bare", "--quiet", str(repository)],
                               check=True, capture_output=True)
            command = ["git", "--git-dir", str(repository), "--work-tree", str(self.workspace)]
        return command

    def _ignored_paths(self):
        """An absent snapshot entry alone cannot prove a file is new."""
        try:
            command = [*self._git_command(), "ls-files", "-o", "-i", "--directory",
                       "--exclude-standard", "-z"]
            # Git can warn about unreadable directories even when it exits successfully.
            with tempfile.TemporaryFile() as errors, subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=errors
            ) as process:
                data = process.stdout.read(IGNORED_LIMIT + 1)
                if len(data) > IGNORED_LIMIT:
                    process.kill()
                    return None
                if process.wait() or errors.tell() or (data and not data.endswith(b"\0")):
                    return None
        except (OSError, subprocess.SubprocessError):
            return None
        return {os.fsdecode(name).rstrip("/") for name in data.split(b"\0") if name}

    def capture(self):
        result = subprocess.run([*self._git_command(), "ls-files", "-c", "-o", "--exclude-standard", "-z"],
                                capture_output=True, check=True)
        files, skipped, total = {}, [], 0
        names = sorted(set(os.fsdecode(result.stdout).split("\0")) - {""})
        for name in names:
            try:
                path = self._path(name)
                if total >= TOTAL_LIMIT or len(files) >= 5000:
                    raise ValueError("Checkpoint budget exhausted")
                entry = self._entry(path, remaining=TOTAL_LIMIT - total)
                if entry is not None:
                    files[name] = entry
                    total += entry.get("size", 0)
            except (ValueError, OSError):
                skipped.append(name)
        return {"files": files, "skipped": skipped}

    def command_paths(self, command):
        """Find explicit external paths without evaluating shell code."""
        if not isinstance(command, str):
            return []
        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = []
        # Also inspect embedded script literals, such as Path('/tmp/example').
        tokens.extend(match.group(2) for match in re.finditer(
            r"([\"'])([^\"'\n]+)\1", command))
        tokens.extend(re.findall(r"(?<![\w/])(?:/|\.\./|~/)[^\s\"'`;|&(){}<>\\]+", command))
        paths = set()
        for token in tokens:
            token = os.path.expandvars(os.path.expanduser(token))
            if not token.startswith(("/", "../")) or "\n" in token:
                continue
            path = Path(os.path.abspath(self.workspace / token))
            if path == Path(path.anchor) or path == self.workspace or self.workspace in path.parents:
                continue
            if path in self.workspace.parents:
                continue
            if any(path == excluded or excluded in path.parents for excluded in self.excluded):
                continue
            paths.add(path)
        return sorted(paths)[:128]

    def capture_paths(self, paths):
        """Bounded snapshots for command summaries only; never used for undo."""
        files, skipped, total = {}, [], 0

        def capture(path):
            nonlocal total
            name = str(path)
            if name in files:
                return
            if any(part in CACHES for part in path.parts):
                return
            if any(path == excluded or excluded in path.parents for excluded in self.excluded):
                return
            try:
                if total >= TOTAL_LIMIT or len(files) >= 5000:
                    raise ValueError("Checkpoint budget exhausted")
                entry = self._entry(path, remaining=TOTAL_LIMIT - total)
                if entry is not None:
                    files[name] = entry
                    total += entry.get("size", 0)
            except (ValueError, OSError):
                skipped.append(name)

        for path in paths:
            if path.is_dir() and not path.is_symlink():
                for parent, directories, names in os.walk(path, followlinks=False):
                    base = Path(parent)
                    directories[:] = sorted(name for name in directories if name not in CACHES
                                             and not any(base / name == excluded or
                                                         excluded in (base / name).parents
                                                         for excluded in self.excluded))
                    for name in sorted(names):
                        capture(base / name)
            else:
                capture(path)
        return {"files": files, "skipped": skipped}

    def _save(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
            json.dump(data, output)
            output.flush()
            os.fsync(output.fileno())
            temporary = output.name
        os.replace(temporary, path)

    @contextmanager
    def _workspace_lock(self):
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.directory / "workspace.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _active(self, *, mark=False):
        # Each live task holds its own file lock. A crash releases it automatically.
        active = False
        for path in self.directory.glob("*.active"):
            with path.open("r+b") as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    active = True
                    if mark:
                        lease.write(b"1")
                else:
                    path.unlink()
        return active

    def start(self, title=""):
        if not self.available:
            return None
        task = uuid4().hex
        # Held until the task finishes: snapshot files exist before a saved checkpoint names them.
        with ExitStack() as stack:
            stack.enter_context(store_lock(self.root))
            with self._workspace_lock():
                overlap = self._active(mark=True)
                lease = (self.directory / (task + ".active")).open("x+b")
                fcntl.flock(lease, fcntl.LOCK_EX)
                self._leases[task] = lease
            self._stores[task] = stack.pop_all()
        try:
            checkpoint = {"id": task, "started": time.time_ns(), "title": title[:100],
                          "before": self.capture(), "after": None, "undone": False,
                          "overlap": overlap, "workspace": str(self.workspace), "session_id": self.session_id}
            self._save(self.directory / (task + ".json"), checkpoint)
            self._save(self.directory / "current.json", checkpoint)
            self._ignored[task] = self._ignored_paths()
            return checkpoint
        except BaseException:
            self._leases.pop(task).close()
            self._stores.pop(task).close()
            raise

    def finish(self, checkpoint):
        if checkpoint is None:
            return
        task = checkpoint["id"]
        with self._stores.pop(task), self._leases.pop(task) as lease:
            ignored = self._ignored.pop(task, None)
            checkpoint["after"] = self.capture()
            checkpoint["unverified"] = self._visibility_changes(checkpoint, ignored)
            with self._workspace_lock():
                checkpoint["overlap"] |= bool(lease.read(1))
                self._save(self.directory / (task + ".json"), checkpoint)
                self._save(self.directory / "current.json", checkpoint)
                Path(lease.name).unlink()

    def _visibility_changes(self, checkpoint, ignored):
        """Distinguish actual additions/deletions from changes in Git visibility."""
        uncertain = []
        for name in self.changed(checkpoint):
            if name not in checkpoint["before"]["files"]:
                if ignored is None or name in ignored or any(str(p) in ignored for p in Path(name).parents):
                    uncertain.append(name)
            elif name not in checkpoint["after"]["files"]:
                try:
                    self._path(name).lstat()
                except FileNotFoundError:
                    continue
                except (OSError, ValueError):
                    pass  # Cannot establish that the path disappeared.
                uncertain.append(name)
        return uncertain

    @staticmethod
    def _unverified(checkpoint):
        if "unverified" in checkpoint:
            return set(checkpoint["unverified"])
        # Older checkpoints did not record whether apparent additions were ignored.
        return checkpoint["after"]["files"].keys() - checkpoint["before"]["files"].keys()

    def history(self, *, unreadable=None):
        saved = {}
        for directory in (self.legacy_directory, self.directory):
            for path in directory.glob("*.json"):
                if path.name == "current.json":
                    continue
                try:
                    item = read_checkpoint(path)
                except ValueError:
                    if unreadable is not None:
                        unreadable.append(path)
                    continue
                if item.get("workspace", str(self.workspace)) == str(self.workspace):
                    saved[item["id"]] = item
        return sorted(saved.values(), key=lambda item: item.get("started", 0), reverse=True)

    def latest(self, task_id=None, *, warnings=None):
        if not self.available:
            raise ValueError("Undo needs Git installed and is disabled in your home directory")
        if task_id is not None and not re.fullmatch(r"[0-9a-f]{1,32}", task_id):
            raise ValueError("Invalid task checkpoint ID")
        unreadable = []
        saved = self.history(unreadable=unreadable)
        if unreadable:
            # Only an explicit read-only lookup may bypass unrelated damaged records.
            message = "\n".join(f"Unreadable checkpoint: {path}" for path in unreadable)
            if warnings is None or not task_id or any(p.stem.startswith(task_id) for p in unreadable):
                raise ValueError(message)
            warnings.append(message)
        if task_id is not None:
            matches = [item for item in saved if item["id"].startswith(task_id)]
            if len(matches) != 1:
                raise ValueError("Task checkpoint ID is missing or ambiguous")
            checkpoint = matches[0]
        else:
            checkpoint = next((item for item in saved if not item["undone"]), None)
            if checkpoint is None:
                raise ValueError("No task checkpoint available; previous tasks were already undone" if saved
                                 else "No task checkpoint in this workspace")
        if checkpoint["after"] is None:
            raise ValueError("The last checkpoint is incomplete; undo is unavailable")
        return checkpoint

    @staticmethod
    def changed(checkpoint):
        before, after = checkpoint["before"], checkpoint["after"]
        skipped = set(before["skipped"]) | set(after["skipped"])
        return sorted(name for name in set(before["files"]) | set(after["files"])
                      if name not in skipped and before["files"].get(name) != after["files"].get(name))

    def _backup(self, name, entry):
        digest = entry["hash"]
        data = (self.objects / digest).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Corrupt backup for {name}")
        return data

    def _text(self, name, entry):
        if entry is None:
            return ""
        if entry["kind"] == "symlink":
            return "symlink: " + entry["target"] + "\n"
        return self._backup(name, entry).decode("utf-8")

    def _format_change(self, name, old, new):
        change = {"path": name, "kind": "added" if old is None else "deleted" if new is None else "edited"}
        try:
            old_text, new_text = self._text(name, old), self._text(name, new)
            if "\0" in old_text or "\0" in new_text:
                raise UnicodeError("Binary content")
            old_lines, new_lines = old_text.splitlines(keepends=True), new_text.splitlines(keepends=True)
            diff = list(difflib.unified_diff(old_lines, new_lines, fromfile="before/" + name,
                                           tofile="after/" + name))
            change["added"] = sum(line.startswith("+") for line in diff[2:])
            change["removed"] = sum(line.startswith("-") for line in diff[2:])
            text = "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                           for line in diff)
            if not text:
                text = (f"{change['kind'].capitalize()} empty file: {name}\n" if old is None or new is None
                        else f"Mode/type change: {name}\n")
        except UnicodeError:
            text = f"Binary change: {name}\n"
            change["binary"] = True
        return change, text

    def file_changes(self, before, after, output_dir):
        """Describe a command's observed delta, preserving its exact diff for later display."""
        changes = []
        checkpoint = {"before": before, "after": after}
        for name in self.changed(checkpoint):
            old, new = before["files"].get(name), after["files"].get(name)
            change, text = self._format_change(name, old, new)
            output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            path = output_dir / (hashlib.sha256(text.encode()).hexdigest() + ".diff")
            with path.open("w", encoding="utf-8") as stream:
                os.chmod(path, 0o600)
                stream.write(text)
            change["diff_path"] = str(path.resolve())
            changes.append(change)
        return changes

    def diff(self, task_id=None):
        warnings, parts = [], []
        checkpoint = self.latest(task_id, warnings=warnings)
        if checkpoint["undone"]:
            return "\n".join([*warnings, "The last task was already undone."])
        uncertain = self._unverified(checkpoint)
        for name in self.changed(checkpoint):
            before = checkpoint["before"]["files"].get(name)
            after = checkpoint["after"]["files"].get(name)
            if name in uncertain:
                parts.append(f"Unverified creation or deletion: {name} (undo unavailable)\n")
                if "unverified" in checkpoint:
                    continue
            _, text = self._format_change(name, before, after)
            parts.append(text)
        skipped = set(checkpoint["before"]["skipped"]) | set(checkpoint["after"]["skipped"])
        if skipped:
            parts.append(f"\n{len(skipped)} excluded or oversized files were not checkpointed.\n")
        return "\n".join(warnings + (parts or ["No file changes in the last task."]))

    def undo(self, task_id=None):
        with store_lock(self.root), self._workspace_lock():
            if self._active():
                raise ValueError("Undo refused while another task is active in this workspace")
            return self._restore(task_id)

    def _restore(self, task_id):
        checkpoint = self.latest(task_id)
        if checkpoint.get("overlap"):
            raise ValueError("Undo refused: overlapping tasks in this workspace. Review /diff " + checkpoint["id"])
        if checkpoint["undone"]:
            raise ValueError("The last task was already undone")
        current = self.directory / "current.json"
        update_current = current.exists() and read_checkpoint(current)["id"] == checkpoint["id"]
        names = self.changed(checkpoint)
        uncertain = self._unverified(checkpoint).intersection(names)
        if uncertain:
            raise ValueError("Undo refused: cannot verify file creation or deletion: "
                             + ", ".join(sorted(uncertain)))
        conflicts = []
        for name in names:
            try:
                if self._entry(self._path(name)) != checkpoint["after"]["files"].get(name):
                    conflicts.append(name)
                before = checkpoint["before"]["files"].get(name)
                if before:
                    parent = self._path(name).parent
                    while parent != self.workspace:
                        if parent.exists() and not parent.is_dir():
                            conflicts.append(name + " (parent is not a directory)")
                            break
                        parent = parent.parent
                if before and before["kind"] == "file":
                    try:
                        self._backup(name, before)
                    except ValueError:
                        conflicts.append(name + " (corrupt backup)")
            except (OSError, ValueError):
                conflicts.append(name)
        if conflicts:
            raise ValueError("Undo refused: files changed after the task: " + ", ".join(conflicts))
        # All conflicts are checked before touching a file. Never reset Git or its index.
        for name in sorted(names, key=lambda item: len(Path(item).parts), reverse=True):
            path = self._path(name)
            before = checkpoint["before"]["files"].get(name)
            if before is None:
                path.unlink(missing_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if before["kind"] == "symlink":
                temporary = path.parent / (".logician-" + uuid4().hex)
                temporary.symlink_to(before["target"])
            else:
                data = self._backup(name, before)
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                    output.write(data)
                    temporary = Path(output.name)
                os.chmod(temporary, before["mode"])
            try:
                os.replace(temporary, path)
            except OSError:
                temporary.unlink(missing_ok=True)
                raise
        checkpoint["undone"] = True
        self._save(self.directory / (checkpoint["id"] + ".json"), checkpoint)
        if update_current:
            self._save(current, checkpoint)
        return names
