"""Background job notifications and controls for the active session."""

import asyncio

from prompt_toolkit.mouse_events import MouseButton, MouseEventType
from rich.text import Text

from .background import ACTIVE
from .session_panel import fit_label

ACTIVE_INTERVAL = 1
MAX_IDLE_INTERVAL = 30


class JobMonitor:
    def __init__(self, current_store, display, *, changed=None):
        self._store = current_store
        self.display = display
        self._jobs = []
        self._owner = None
        self._visible = ()
        self._actions = set()
        self._wake = changed if changed is not None else asyncio.Event()
        self._list_request = None

    def _current(self, store):
        current = self._store()
        return store is not None and current is not None and current.directory == store.directory

    def remaining(self):
        store = self._store()
        if store is None or store.directory != self._owner:
            return []
        return [job["job_id"] for job in self._jobs if job["state"] in ACTIVE]

    async def close(self):
        for task in self._actions:
            task.cancel()
        await asyncio.gather(*self._actions, return_exceptions=True)

    async def refresh(self):
        store = self._store()
        if store is None:
            return
        loaded = await store.list()
        if not self._current(store):
            return
        previous = (
            {job["job_id"]: job for job in self._jobs} if self._owner == store.directory else {}
        )
        for job in loaded:
            if previous.get(job["job_id"], {}).get("state") in ACTIVE and job["state"] in {
                "exited",
                "failed",
                "timed_out",
            }:
                failed = job.get("error") or job.get("exit_code") not in (None, 0)
                self.display.console.print(
                    Text(
                        f"Background job {job['job_id']} · {job['state']}"
                        f" · exit {job.get('exit_code')} · /jobs logs {job['job_id']}",
                        style=self.display.styles["warn" if failed else "muted"],
                    )
                )
        visible = tuple((job["job_id"], job["state"], job.get("command", ""))
                        for job in loaded if job["state"] in ACTIVE)[:3]
        changed = visible != self._visible or (visible and self._owner != store.directory)
        self._jobs, self._owner, self._visible = loaded, store.directory, visible
        if changed:
            self.display.screen.invalidate()

    def _print_jobs(self):
        jobs = self._jobs
        self.display.console.print(
            Text("Background jobs (current session)", style=self.display.styles["heading"])
        )
        for job in jobs:
            self.display.console.print(
                Text(
                    f"{job['job_id']} · {job['state']} · {job['command']}\n"
                    f"  Log: {job['output_path']}"
                )
            )
        if not jobs:
            self.display.console.print(
                "No background jobs in this session.", style=self.display.styles["muted"]
            )
        self.display.console.print(
            "/jobs logs JOB_ID · /jobs stop JOB_ID", style=self.display.styles["muted"]
        )

    async def _action(self, action, job_id, store):
        try:
            info = await getattr(store, action)(job_id)
            if not self._current(store):
                return
            self.display.console.print(
                Text(
                    f"Job {info['job_id']} · {info['state']}", style=self.display.styles["tool"]
                )
            )
            if action == "logs":
                self.display.console.print(Text(info["output"] or "No output yet."))
        except (ValueError, OSError) as error:
            if not self._current(store):
                return
            self.display.console.print(Text(str(error), style=self.display.styles["warn"]))
        self._wake.set()

    def launch(self, action, job_id=None, store=None):
        store = store or self._store()
        if not self._current(store):
            return
        if action == "list":
            self._list_request = store
            self._wake.set()
            return
        task = asyncio.create_task(self._action(action, job_id, store))
        self._actions.add(task)
        task.add_done_callback(self._actions.discard)

    def rows(self):
        parts = []
        store = self._store()
        if store is None or self._owner != store.directory:
            return parts
        for job_id, state, command in self._visible:
            label = fit_label(
                command, max(0, self.display.screen.app.output.get_size().columns - 58)
            )
            parts.append(("class:status-muted", f"Job {job_id} · {state} · {label} "))
            for action, title in (("logs", "View logs"), ("stop", "Stop")):

                def click(event, action=action, job_id=job_id, owner=store):
                    if (
                        event.event_type != MouseEventType.MOUSE_UP
                        or event.button != MouseButton.LEFT
                    ):
                        return NotImplemented
                    self.launch(action, job_id, owner)

                parts.append(("class:composer-mode", f" [{title}]", click))
            parts.append(("", "\n"))
        return parts

    async def _wait(self, delay):
        try:
            async with asyncio.timeout(delay):
                await self._wake.wait()
        except TimeoutError:
            pass

    async def run(self):
        delay = ACTIVE_INTERVAL
        while True:
            # Clear before scanning so changes arriving during a read trigger another pass.
            if self._wake.is_set():
                delay = ACTIVE_INTERVAL
            self._wake.clear()
            request, self._list_request = self._list_request, None
            try:
                await self.refresh()
                if request is not None and self._current(request):
                    self._print_jobs()
            except (OSError, ValueError) as error:
                if request is not None and self._current(request):
                    self.display.console.print(Text(str(error), style=self.display.styles["warn"]))
            active = bool(self.remaining())
            await self._wait(ACTIVE_INTERVAL if active else delay)
            delay = ACTIVE_INTERVAL if active else min(MAX_IDLE_INTERVAL, delay * 2)
