"""/copy code finds the blocks a reader sees in the rendered answer."""

import pytest

from logician.commands import code_blocks


@pytest.mark.parametrize("text,expected", [
    ("1. Run this:\n\n   ```sh\n   make x\n     indented\n   ```\n2. Then:\n\n   ```sh\n   make y\n   ```\n",
     ["make x\n  indented\n", "make y\n"]),
    ("````md\n```py\nprint(1)\n```\n````\n", ["```py\nprint(1)\n```\n"]),
    ("~~~sh\nls\n~~~\n", ["ls\n"]),
    ("> ```sh\n> ls\n> ```\n", ["ls\n"]),
    ("```py\na\n\n\nb\n```\ntext\n```\nc\n```", ["a\n\n\nb\n", "c\n"]),
    ("Use `ls`, or ```ls -l``` here.", []),
])
def test_blocks_match_the_rendered_answer(text, expected):
    assert code_blocks(text) == expected
