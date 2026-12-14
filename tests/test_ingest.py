import pytest

from dq_agent.ingest import IngestError, IngestLimits, MalformedRow, clean_header, load_csv


def test_loads_values_as_exact_strings_indexed_by_line(write_csv):
    loaded = load_csv(write_csv("id,code,amount\n1,007, 3.50 \n2,010,4\n"))

    assert list(loaded.frame.columns) == ["id", "code", "amount"]
    assert list(loaded.frame.index) == [2, 3]
    assert loaded.frame.loc[2, "code"] == "007"
    assert loaded.frame.loc[2, "amount"] == " 3.50 "
    assert loaded.report.row_count == 2
    assert loaded.report.delimiter == ","


@pytest.mark.parametrize("delimiter", [";", "\t", "|"])
def test_detects_delimiter(write_csv, delimiter):
    text = delimiter.join(["a", "b", "c"]) + "\n" + delimiter.join(["1", "2", "3"]) + "\n"
    loaded = load_csv(write_csv(text))

    assert loaded.report.delimiter == delimiter
    assert list(loaded.frame.columns) == ["a", "b", "c"]


def test_explicit_delimiter_overrides_detection(write_csv):
    loaded = load_csv(write_csv("a;b\n1;2\n"), delimiter=",")

    assert list(loaded.frame.columns) == ["a;b"]


def test_single_column_file_falls_back_to_comma(write_csv):
    loaded = load_csv(write_csv("name\nalice\nbob\n"))

    assert loaded.report.delimiter == ","
    assert list(loaded.frame["name"]) == ["alice", "bob"]


def test_strips_utf8_bom(write_csv):
    loaded = load_csv(write_csv("﻿id,name\n1,Zoë\n".encode("utf-8")))

    assert loaded.report.encoding == "utf-8-sig"
    assert list(loaded.frame.columns) == ["id", "name"]
    assert loaded.frame.iloc[0]["name"] == "Zoë"


def test_falls_back_to_cp1252(write_csv):
    loaded = load_csv(write_csv("id,name\n1,Café €\n".encode("cp1252")))

    assert loaded.report.encoding == "cp1252"
    assert loaded.frame.iloc[0]["name"] == "Café €"


def test_handles_crlf_quoted_delimiters_and_embedded_newlines(write_csv):
    loaded = load_csv(write_csv('id,note\r\n1,"a, b"\r\n2,"line one\nline two"\r\n3,"say ""hi"""\r\n'))

    assert list(loaded.frame["note"]) == ["a, b", "line one\nline two", 'say "hi"']
    assert list(loaded.frame.index) == [2, 4, 5]  # a record's line is where it ends


def test_malformed_rows_are_reported_not_loaded(write_csv):
    loaded = load_csv(write_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n10,11,12\n"))

    assert list(loaded.frame.index) == [2, 5]
    assert loaded.report.malformed_rows == (
        MalformedRow(line=3, field_count=2, fields=("4", "5")),
        MalformedRow(line=4, field_count=4, fields=("6", "7", "8", "9")),
    )


def test_blank_lines_are_counted(write_csv):
    loaded = load_csv(write_csv("\na,b\n1,2\n\n\n3,4\n"))

    assert loaded.report.blank_line_count == 3
    assert list(loaded.frame.index) == [3, 6]


def test_row_of_empty_fields_is_kept_as_data(write_csv):
    loaded = load_csv(write_csv("a,b\n,\n"))

    assert loaded.report.row_count == 1
    assert loaded.report.blank_line_count == 0


def test_header_only_file_gives_empty_frame(write_csv):
    loaded = load_csv(write_csv("a,b,c\n"))

    assert loaded.frame.empty
    assert list(loaded.frame.columns) == ["a", "b", "c"]


def test_header_renames_are_recorded():
    names, renamed = clean_header([" id ", "", "name", "name", "name"])

    assert names == ["id", "column_2", "name", "name_2", "name_3"]
    assert renamed == {"id": " id ", "column_2": "", "name_2": "name", "name_3": "name"}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (["id", "id", "id_2"], ["id", "id_3", "id_2"]),
        (["id_2", "id", "id"], ["id_2", "id", "id_3"]),
        (["", "column_1"], ["column_1_2", "column_1"]),
        (["column_2", ""], ["column_2", "column_2_2"]),
        (["a", " a", "a ", "a_2"], ["a", "a_3", "a_4", "a_2"]),
    ],
)
def test_generated_names_never_collide_with_header_names(raw, expected):
    names, renamed = clean_header(raw)

    assert names == expected
    assert len(set(names)) == len(names)
    assert renamed == {new: old for new, old in zip(names, raw) if new != old}


def test_colliding_header_loads_every_column(write_csv):
    loaded = load_csv(write_csv("id,id,id_2\n1,2,3\n"))

    assert list(loaded.frame.columns) == ["id", "id_3", "id_2"]
    assert loaded.frame.iloc[0].tolist() == ["1", "2", "3"]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "empty"),
        ("\n\n", "empty"),
        (b"id,name\n1,a\x00b\n", "NUL bytes"),
        ('id,note\n1,"never closed\n2,x\n', "unparseable"),
    ],
)
def test_unreadable_files_raise(write_csv, content, message):
    with pytest.raises(IngestError, match=message):
        load_csv(write_csv(content))


def test_missing_file_raises(tmp_path):
    with pytest.raises(IngestError, match="no such file"):
        load_csv(tmp_path / "absent.csv")


def test_byte_limit(write_csv):
    with pytest.raises(IngestError, match="exceeds the limit"):
        load_csv(write_csv("a,b\n1,2\n"), IngestLimits(max_bytes=4))


def test_row_limit_counts_malformed_rows_and_never_truncates(write_csv):
    path = write_csv("a,b\n1,2\n3\n5,6\n")

    assert load_csv(path, IngestLimits(max_rows=3)).report.row_count == 2
    with pytest.raises(IngestError, match="more than 2 data rows"):
        load_csv(path, IngestLimits(max_rows=2))


def test_column_limit(write_csv):
    with pytest.raises(IngestError, match="columns"):
        load_csv(write_csv("a,b,c\n1,2,3\n"), IngestLimits(max_columns=2))
