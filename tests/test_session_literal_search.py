"""Session searches match text as seen in the conversation."""

import pytest

from logician.session import Session


@pytest.mark.parametrize("query", ['print("HELLO")', r"C:\work\src"])
def test_search_literal_text_in_older_message(tmp_path, query):
    session = Session(tmp_path, tmp_path)
    try:
        session.append([{"role": "user", "content": "Review this code"},
                        {"role": "assistant", "content": r'Run print("hello") under C:\work\src'}])
        session.append([{"role": "user", "content": "Next question"}])
    finally:
        session.close()

    matches = Session.list(tmp_path, tmp_path, query)
    assert [item["id"] for item in matches] == [session.id]
