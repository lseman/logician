"""An export is headed by the session's current name and model."""

from logician.export import render
from logician.session import Session


def connection(model):
    return {"name": None, "config": {"model": model, "base_url": "http://local/v1"}}


def test_latest_name_and_model_head_the_export(tmp_path):
    session = Session(tmp_path / "state", tmp_path)
    session.bind_config(connection("first-model"), "auto")  # Agents record the connection before any message.
    session.append([{"role": "user", "content": "Fix the parser"}])
    page = render(session)
    assert "<h1>Fix the parser</h1>" in page and "first-model" in page
    session.rename("Parser repair")
    session.bind_config(connection("second-model"), "auto")
    session.set_retry_available(True)
    page = render(session)
    assert "<h1>Parser repair</h1>" in page and "<title>Parser repair</title>" in page
    assert "second-model" in page and "first-model" not in page
    session.close()
