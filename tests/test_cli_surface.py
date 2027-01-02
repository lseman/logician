"""The main CLI names itself logician and answers --version."""

import subprocess
import sys


def run(*args):
    return subprocess.run([sys.executable, "-m", "logician", *args],
                          check=False, capture_output=True, text=True, timeout=30)


def test_help_names_logician():
    result = run("--help")
    assert result.returncode == 0
    assert "usage: logician " in result.stdout


def test_version_reports_the_package_version():
    result = run("--version")
    assert result.returncode == 0
    assert result.stdout.strip().startswith("logician ")


def test_snapcompact_usage_names_the_subcommand():
    result = run("snapcompact")
    assert "usage: logician snapcompact " in result.stderr
