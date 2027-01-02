from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.text import Text

from logician.composer import TerminalScreen


def test_transcript_highlights_casefolded_matches_across_styles(tmp_path):
    with create_pipe_input() as pipe:
        screen = TerminalScreen(tmp_path, list, [], lambda text: None, lambda: False,
                                lambda: None, terminal_input=pipe, terminal_output=DummyOutput())
        screen.print_block("answer", Text.assemble("See ", ("Straße", "bold"), ".py and Straße.py StraßeXpy"))
        assert screen.find("STRASSE.py") == 1
        screen._content()
        fragments = screen._history_fragments
        assert "".join(text for _, text in fragments) == "See Straße.py and Straße.py StraßeXpy\n"
        assert "".join(text for style, text in fragments if "reverse" in style) == "Straße.pyStraße.py"
        assert [text for style, text in fragments if "bold" in style] == ["Straße"]
        assert screen.find("ee Str") == 1
        screen._content()
        highlighted = [text for style, text in screen._history_fragments if "reverse" in style]
        assert highlighted == ["ee ", "Str"]
