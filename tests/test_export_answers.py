import json

from logician.export import render
from logician.session import Session


def test_export_keeps_answers_and_dismissals(tmp_path):
    session = Session(tmp_path / "state", tmp_path)
    try:
        for index, answers in enumerate([{"city": "São <Paulo> & 東京"}, "__dismissed__"]):
            session.append([{"role": "tool", "tool_call_id": str(index),
                             "content": json.dumps({"answers": answers})}])
        page = render(session)
    finally:
        session.close()

    assert "city" in page
    assert "São &lt;Paulo&gt; &amp; 東京" in page
    assert "dismissed" in page
    assert "no output" not in page
