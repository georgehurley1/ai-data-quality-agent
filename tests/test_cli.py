import json
import subprocess
import sys

import pytest

from dq_agent.cli import main

from conftest import SAMPLE_CSV


def test_profile_prints_report(capsys):
    assert main(["profile", str(SAMPLE_CSV)]) == 0

    out = capsys.readouterr().out
    assert "Rows: 29 loaded, 2 malformed (not loaded)" in out
    assert "Malformed line 25" in out
    assert "age [integer]" in out
    assert "line 6: 'thirty-two'" in out


def test_profile_json(capsys):
    assert main(["profile", str(SAMPLE_CSV), "--json"]) == 0

    data = json.loads(capsys.readouterr().out)
    assert data["row_count"] == 29
    assert len(data["columns"]) == 8


def test_ingest_error_goes_to_stderr_with_exit_code_1(tmp_path, capsys):
    assert main(["profile", str(tmp_path / "missing.csv")]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err and "no such file" in captured.err


def test_limit_flags_are_applied(capsys):
    assert main(["profile", str(SAMPLE_CSV), "--max-rows", "5"]) == 1
    assert "more than 5 data rows" in capsys.readouterr().err


def test_tab_delimiter_flag(write_csv, capsys):
    path = write_csv("a\tb\n1\t2\n")
    assert main(["profile", str(path), "--delimiter", "\\t", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["source"]["delimiter"] == "\t"


@pytest.mark.parametrize("args", [["profile"], ["profile", "x.csv", "--max-rows", "0"], ["profile", "x.csv", "--delimiter", ";;"]])
def test_bad_arguments_exit_2(args):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_runs_as_module():
    result = subprocess.run(
        [sys.executable, "-m", "dq_agent", "profile", str(SAMPLE_CSV)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0
    assert "signup_date [datetime]" in result.stdout
