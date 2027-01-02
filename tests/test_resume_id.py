import pytest

from logician.cli import parser
from logician.session import Session


def test_empty_resume_id_does_not_start_a_fresh_conversation(tmp_path):
    args = parser().parse_args(["--resume", "", "Continue the task"])
    state = tmp_path / "state"
    with pytest.raises(ValueError, match="Invalid session ID"):
        Session(state, tmp_path, args.resume).close()
    assert not list((state / "sessions").glob("*.jsonl"))
