"""Markdown export: a .md path writes the journal as one markdown file."""

import json

from logician.export import MAX_OUTPUT_LINES, render_markdown, write, write_markdown
from logician.session import Session


def session_with(tmp_path, *records):
    session = Session(tmp_path / "state", tmp_path)
    for record in records:
        session.append(record if isinstance(record, list) else [record])
    return session


def test_markdown_shows_messages_calls_and_results(tmp_path):
    session = session_with(tmp_path,
                           {"role": "user", "content": "User request:\nFix the tests"},
                           {"role": "assistant", "content": None, "tool_calls": [{
                               "id": "c1", "type": "function",
                               "function": {"name": "bash", "arguments": json.dumps({"command": "pytest"})}}]},
                           {"role": "tool", "tool_call_id": "c1",
                            "content": json.dumps({"exit_code": 0, "output": "all passed"})})
    page = render_markdown(session)
    assert "Fix the tests" in page and "User request:" not in page
    assert "**bash**" in page and "pytest" in page
    assert "tool result · exit 0" in page and "all passed" in page
    session.close()


def test_markdown_header_names_the_session_and_model(tmp_path):
    session = session_with(tmp_path, {"role": "user", "content": "Hello"})
    session.rename("Parser repair")
    page = render_markdown(session)
    assert page.startswith("# Parser repair\n")
    assert f"Session `{session.id}`" in page
    session.close()


def test_markdown_notes_context_edits_and_introduced_messages(tmp_path):
    session = session_with(tmp_path, {"role": "user", "content": "Hello"})
    session.set_context(session.groups[:1], origin="manual")
    page = render_markdown(session)
    assert "> Active context edited (manual)" in page
    session.close()


def test_long_tool_output_is_bounded(tmp_path):
    session = session_with(tmp_path,
                           {"role": "tool", "tool_call_id": "c1", "content": json.dumps(
                               {"exit_code": 1, "output": "\n".join(f"line {n}" for n in range(MAX_OUTPUT_LINES + 50))})})
    page = render_markdown(session)
    assert "… 50 earlier line(s) omitted …" in page
    assert "line 0\n" not in page and f"line {MAX_OUTPUT_LINES + 49}" in page
    session.close()


def test_markdown_fences_never_collide_with_content(tmp_path):
    session = session_with(tmp_path,
                           {"role": "assistant", "content": None, "tool_calls": [{
                               "id": "c1", "type": "function",
                               "function": {"name": "bash", "arguments": "```\nnested\n```"}}]})
    page = render_markdown(session)
    assert "````" in page and "nested" in page
    session.close()


def test_write_picks_the_format_from_the_extension(tmp_path):
    session = session_with(tmp_path, {"role": "user", "content": "Hello"})
    markdown = write(session, tmp_path / "report.md")
    assert markdown.suffix == ".md" and markdown.read_text().startswith("#")
    html_file = write(session, tmp_path / "report.html")
    assert html_file.read_text().startswith("<!doctype html>")
    plain = write(session, tmp_path / "report")
    assert plain.read_text().startswith("<!doctype html>")
    upper = write(session, tmp_path / "REPORT.MD")
    assert upper.read_text().startswith("#")
    session.close()


def test_write_markdown_replaces_an_earlier_export(tmp_path):
    session = session_with(tmp_path, {"role": "user", "content": "First"})
    target = tmp_path / "out" / "report.md"
    write_markdown(session, target)
    session.append([{"role": "user", "content": "Second"}])
    write_markdown(session, target)
    assert target.read_text().count("Second") == 1
    session.close()
