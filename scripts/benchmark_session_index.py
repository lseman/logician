"""Time the sessions sidebar against synthetic journals without touching user data."""

import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from logician.session_panel import SessionPanel


def main():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        sessions = root / "sessions"
        sessions.mkdir()
        header = json.dumps({"type": "session", "workspace": folder, "at": "2026-01-01"})
        row = json.dumps({"type": "messages", "at": "2026-01-02", "messages": [
            {"role": "user", "content": "Review this"},
            {"role": "assistant", "content": "x" * 16000}]})
        for i in range(1000):
            (sessions / f"{i}.jsonl").write_text(f"{header}\n{row}\n")
        panel = SessionPanel(root, root, current=None, resume=None, closed=lambda: None)

        def measure():
            start = perf_counter()
            panel.open()
            elapsed = (perf_counter() - start) * 1000
            assert len(panel.matches) == 1000
            panel.close()
            return elapsed

        first = measure()
        warm = median(measure() for _ in range(5))
        with (sessions / "1.jsonl").open("a") as stream:
            stream.write(json.dumps({"type": "rename", "name": "Edited", "at": "2026-01-03"}) + "\n")
        changed = measure()
        print(f"First open {first:.1f} ms, warm median {warm:.1f} ms, one change {changed:.1f} ms")


if __name__ == "__main__":
    main()
