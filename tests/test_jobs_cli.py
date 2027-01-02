"""logician jobs --session accepts the full ID, a unique prefix, or a session name."""

import json

import pytest

from logician.background import main
from logician.session import Session


def named_session(tmp_path, name, session_id=None):
    session = Session(tmp_path, tmp_path / "ws", session_id)
    session.append([{"role": "user", "content": "hello"}])
    session.rename(name)
    session.close()
    return session.id


def test_full_id_still_works(tmp_path, capsys):
    session_id = named_session(tmp_path, "alpha")
    main(["--session", session_id, "list"], tmp_path)
    assert json.loads(capsys.readouterr().out) == []


def test_unique_prefix_resolves(tmp_path, capsys):
    session_id = named_session(tmp_path, "alpha")
    main(["--session", session_id[:8], "list"], tmp_path)
    assert json.loads(capsys.readouterr().out) == []


def test_name_resolves(tmp_path, capsys):
    named_session(tmp_path, "Parser repair")
    main(["--session", "parser repair", "list"], tmp_path)
    assert json.loads(capsys.readouterr().out) == []


def test_ambiguous_name_is_rejected(tmp_path):
    named_session(tmp_path, "same")
    named_session(tmp_path, "same")
    with pytest.raises(SystemExit) as exit_info:
        main(["--session", "same", "list"], tmp_path)
    assert exit_info.value.code == 2


def test_unknown_argument_is_rejected(tmp_path):
    named_session(tmp_path, "alpha")
    with pytest.raises(SystemExit) as exit_info:
        main(["--session", "zzz", "list"], tmp_path)
    assert exit_info.value.code == 2
