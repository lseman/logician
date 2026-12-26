"""Read committed records from session journals."""

import json


def journal_rows(journal, *, repair=False):
    """A newline commits a record. Only the locked writer can discard a torn tail."""
    for line in journal:
        if not line.endswith(b"\n"):
            if repair:
                journal.truncate(journal.tell() - len(line))
            return
        yield json.loads(line)


def records(path, *, workspace=None):
    """Read committed JSONL records, skipping unrelated journals after the header."""
    with path.open("rb") as journal:
        rows = journal_rows(journal)
        try:
            header = next(rows)
        except StopIteration:
            return []
        if workspace is not None and header.get("workspace") != str(workspace):
            return []
        return [header, *rows]
