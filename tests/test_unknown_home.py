"""Text that looks like another user's home directory never raises while typing or sending."""

from types import SimpleNamespace

import pytest
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document

from logician.attachments import Attachments
from logician.composer import CommandCompleter


@pytest.mark.parametrize("text", ["see @~no-such-user", "@~no-such-user/file"])
def test_completing_an_unknown_home_offers_nothing(tmp_path, text):
    completer = CommandCompleter({}, tmp_path)
    assert list(completer.get_completions(Document(text), CompleteEvent())) == []


def test_a_message_naming_an_unknown_home_is_not_a_dropped_image(tmp_path):
    attachments = Attachments(tmp_path, SimpleNamespace())
    assert attachments.drop("~no-such-user/shot.png", tmp_path) is False
