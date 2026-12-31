"""One badly encoded byte in instructions must not stop a session."""

from types import SimpleNamespace

from logician.agent import Agent
from logician.session import Session
from logician.skills import discover, prepare_prompt


def test_project_instructions_keep_readable_text(tmp_path):
    (tmp_path / "AGENTS.md").write_bytes(b"Run the caf\xe9 tests with pytest. \xe2\x9c\x93\n")
    session = Session(tmp_path / "state", tmp_path)
    try:
        agent = Agent(SimpleNamespace(workspace=tmp_path, max_turns=1), session, SimpleNamespace(), None,
                      lambda *_args, **_data: None)
        assert "Run the caf\ufffd tests with pytest. \u2713" in agent.system
    finally:
        session.close()


def test_invoked_skill_keeps_readable_text(tmp_path):
    directory = tmp_path / "skills" / "demo"
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_bytes(b"---\nname: demo\n---\nServe caf\xe9 pages.\n")
    prompt, selected = prepare_prompt("/skill demo go", discover(tmp_path / "skills"))
    assert "Serve caf\ufffd pages." in prompt and [skill.name for skill in selected] == ["demo"]
