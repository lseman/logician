import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from logician.job_monitor import JobMonitor


async def test_session_change_discards_late_listing_and_old_controls():
    current = SimpleNamespace(directory="first", list=AsyncMock(), stop=AsyncMock())
    first = current
    display = Mock()
    jobs = JobMonitor(lambda: current, display)
    first.list.return_value = [{"job_id": "job", "state": "running"}]
    await jobs.refresh()
    assert jobs.remaining() == ["job"]

    async def switch():
        nonlocal current
        current = SimpleNamespace(directory="second", list=AsyncMock(return_value=[]))
        return [{"job_id": "job", "state": "exited"}]

    first.list.side_effect = switch
    await jobs.refresh()
    assert not jobs.remaining()
    assert jobs.rows() == []
    display.console.print.assert_not_called()
    jobs.launch("stop", "job", first)
    await jobs.close()
    first.stop.assert_not_called()


async def test_polling_redraws_only_changed_visible_rows():
    store = SimpleNamespace(directory="first", list=AsyncMock(return_value=[]))
    display = Mock()
    monitor = JobMonitor(lambda: store, display)
    redraw = display.screen.invalidate
    await monitor.refresh()
    redraw.assert_not_called()
    jobs = [{"job_id": str(i), "state": "running", "command": "test"} for i in range(4)]
    store.list.return_value = jobs
    await monitor.refresh()
    redraw.assert_called_once()
    jobs[0]["elapsed"] = 10
    jobs[3]["command"] = "hidden"
    await monitor.refresh()
    redraw.assert_called_once()
    jobs[0]["command"] = "new"
    await monitor.refresh()
    assert redraw.call_count == 2
    store.list.return_value = []
    await monitor.refresh()
    assert redraw.call_count == 3


async def test_idle_delay_is_bounded_and_resets_for_active_jobs(monkeypatch):
    store = SimpleNamespace(directory="session", list=AsyncMock(return_value=[]))
    monitor = JobMonitor(lambda: store, Mock())
    intervals = []

    async def advance(delay):
        intervals.append(delay)
        if len(intervals) == 7:
            store.list.return_value = [{"job_id": "job", "state": "unknown"}]
        if len(intervals) == 9:
            store.list.return_value = []
        if len(intervals) == 12:
            raise asyncio.CancelledError

    monkeypatch.setattr(monitor, "_wait", advance)
    with pytest.raises(asyncio.CancelledError):
        await monitor.run()
    assert intervals == [1, 2, 4, 8, 16, 30, 30, 1, 1, 1, 2, 4]


async def test_list_while_scanning_wakes_once_and_uses_fresh_snapshot(monkeypatch):
    from logician import job_monitor

    monkeypatch.setattr(job_monitor, "ACTIVE_INTERVAL", 60)
    display = Mock(styles={"heading": "", "muted": ""})
    entered, release, printed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    display.console.print.side_effect = lambda *args, **kwargs: printed.set()

    async def scan():
        entered.set()
        await release.wait()
        return []

    store = SimpleNamespace(directory="session", list=AsyncMock(side_effect=scan))
    monitor = JobMonitor(lambda: store, display)
    running = asyncio.create_task(monitor.run())
    try:
        await asyncio.wait_for(entered.wait(), 2)
        monitor.launch("list")
        release.set()
        await asyncio.wait_for(printed.wait(), 2)
        assert store.list.await_count == 2
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


async def test_switching_session_wakes_idle_monitor(tmp_path, monkeypatch):
    from logician import job_monitor
    from logician.shell import Shell

    monkeypatch.setattr(job_monitor, "ACTIVE_INTERVAL", 60)
    shell = Shell(tmp_path, Mock(), output_dir=tmp_path / "first")
    monitor = JobMonitor(lambda: shell.background_jobs, Mock(), changed=shell.jobs_changed)
    waiting = asyncio.Event()
    wait = monitor._wait

    async def observe(delay):
        waiting.set()
        await wait(delay)

    monkeypatch.setattr(monitor, "_wait", observe)
    running = asyncio.create_task(monitor.run())
    try:
        await asyncio.wait_for(waiting.wait(), 2)
        waiting.clear()
        shell.output_dir = tmp_path / "second"
        shell.background_jobs.list = AsyncMock(return_value=[{"job_id": "new", "state": "running"}])
        await asyncio.wait_for(waiting.wait(), 2)
        assert monitor.remaining() == ["new"]
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await shell.close()
