"""A setting the session cannot store is refused before anything changes."""

import pytest
from test_connections import connected  # noqa: F401 -- shared fixture


async def test_an_unsupported_effort_leaves_a_session_connection_usable(connected):  # noqa: F811
    app = connected
    await app.commands.execute("/connection Remote")  # Not the default, so settings are not written.
    before = app.agent.config
    with pytest.raises(ValueError, match="reasoning_effort"):
        await app.commands.execute("/effort extreme")
    assert app.agent.config is before
    await app.commands.execute("/model another")
    assert app.agent.session.connection["config"]["model"] == "another"
    assert app.agent.config.reasoning_effort == "low"
