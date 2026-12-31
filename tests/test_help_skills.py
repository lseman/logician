"""/help shows how to invoke a skill, in the form the message parser accepts."""

import io
import re

from rich.console import Console

from logician.skills import Skill, prepare_prompt
from logician.ui import Display


def test_help_shows_a_skill_invocation_that_works(tmp_path):
    stream = io.StringIO()
    Display(interactive=True, console=Console(file=stream, width=120, color_system=None)).help()
    row = next((line for line in stream.getvalue().splitlines() if "$skill-name" in line), "")
    assert "/skills" in row

    path = tmp_path / "SKILL.md"
    path.write_text("---\nname: skill-name\ndescription: Example\n---\nBODY\n")
    skill = Skill(name="skill-name", key="skill-name", description="Example", path=path)
    form = re.search(r"\$[\w-]+", row)[0]
    assert prepare_prompt(f"Fix this with {form}", [skill])[1] == [skill]
