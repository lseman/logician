"""Messages added by editing the context file appear in the export."""

import json

from PIL import Image

from logician.export import render
from logician.session import Session


def test_observation_added_through_the_context_file_is_exported(tmp_path):
    session = Session(tmp_path / "state", tmp_path)
    session.append([{"role": "user", "content": "Check the page"}])
    session.append([{"role": "assistant", "content": "Taking a screenshot"}])
    Image.new("RGB", (4, 4), "red").save(tmp_path / "shot.png")
    messages = json.loads(session.context_path.read_text())
    messages.append({"role": "user", "content": "Inspect this screenshot", "images": [{"path": "shot.png"}]})
    session.context_path.write_text(json.dumps(messages))
    assert session.adopt_context()["changed"]
    session.append([{"role": "assistant", "content": "It is red"}])
    page = render(session)
    assert page.count("Inspect this screenshot") == 1 and "data:image/png;base64," in page
    order = [page.index(text) for text in ("Taking a screenshot", "Active context edited",
                                           "Inspect this screenshot", "It is red")]
    assert order == sorted(order)
    session.close()
