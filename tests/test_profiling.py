import json

import pandas as pd
import pytest

from dq_agent.ingest import load_csv
from dq_agent.profiling import ColumnType, profile_csv, profile_dataset
from dq_agent.profiling.column import find_outliers, profile_column, value_shape
from dq_agent.profiling.models import ValueCount, ValueExample

from conftest import SAMPLE_CSV


def column(values, start_line=2):
    return pd.Series(values, index=range(start_line, start_line + len(values)), dtype=object)


def test_null_counts_and_how_nulls_were_written():
    profile = profile_column("x", column(["1", "", "N/A", " ", "2", "N/A"]))

    assert profile.null_count == 4
    assert profile.null_ratio == pytest.approx(4 / 6)
    assert profile.null_tokens == (ValueCount("N/A", 2), ValueCount("", 1), ValueCount(" ", 1))


def test_nonconforming_examples_carry_line_numbers():
    profile = profile_column("age", column(["30", "31", "32", "33", "34", "35", "36", "37", "38", "abc"]))

    assert profile.inferred_type == ColumnType.INTEGER
    assert profile.nonconforming_count == 1
    assert profile.nonconforming_examples == (ValueExample(line=11, value="abc"),)


def test_numeric_stats_ignore_nonconforming_values():
    stats = profile_column("n", column(["1", "2", "3", "4", "x", "5", "6", "7", "8", "9", "10"])).numeric

    assert (stats.minimum, stats.maximum, stats.mean, stats.median) == (1, 10, 5.5, 5.5)


def test_iqr_outliers_report_original_text():
    numbers = pd.Series([10.0, 11, 12, 13, 14, 15, 16, 500], index=range(2, 10))
    originals = pd.Series(["10", "11", "12", "13", "14", "15", "16", "500.0"], index=range(2, 10))

    report = find_outliers(numbers, originals)

    assert report.count == 1
    assert report.examples == (ValueExample(line=9, value="500.0"),)


def test_no_outlier_report_for_small_columns():
    assert profile_column("n", column(["1", "2", "1000"])).outliers is None


def test_whitespace_and_patterns():
    profile = profile_column("code", column(["AB-12", " CD-34", "ef-56 "]))

    assert profile.text.padded_count == 2
    assert profile.top_values[0] == ValueCount("AB-12", 1)  # stripped for counting
    assert profile.text.top_patterns == (ValueCount("A-9", 2), ValueCount("a-9", 1))


@pytest.mark.parametrize(
    ("value", "shape"),
    [("john.doe@example.com", "a.a@a.a"), ("2024-01-15", "9-9-9"), ("O'Brien", "A'Aa"), ("", "")],
)
def test_value_shape(value, shape):
    assert value_shape(value) == shape


def test_all_null_column_is_empty_type():
    profile = profile_column("x", column(["", "NULL", "n/a"]))

    assert profile.inferred_type == ColumnType.EMPTY
    assert profile.distinct_count == 0
    assert profile.numeric is None
    assert profile.text is None


def test_duplicate_rows_grouped_by_line(write_csv):
    profile = profile_dataset(load_csv(write_csv("a,b\n1,x\n2,y\n1,x\n1,x\n2,z\n")))

    assert profile.duplicate_row_groups == ((2, 4, 5),)
    assert profile.duplicate_row_count == 2


def test_header_only_file_profiles_cleanly(write_csv):
    profile = profile_csv(write_csv("a,b\n"))

    assert profile.row_count == 0
    assert [c.inferred_type for c in profile.columns] == [ColumnType.EMPTY, ColumnType.EMPTY]
    assert [c.null_ratio for c in profile.columns] == [0.0, 0.0]


def test_profile_serialises_to_json(write_csv):
    data = json.loads(json.dumps(profile_csv(write_csv("a,b\n1,x\n2\n")).to_dict()))

    assert data["source"]["malformed_rows"] == [{"line": 3, "field_count": 1, "fields": ["2"]}]
    assert data["columns"][0]["inferred_type"] == "integer"


@pytest.fixture(scope="module")
def sample_profile():
    return profile_csv(SAMPLE_CSV)


class TestSampleDataset:
    """The sample CSV has known, deliberate defects; the profile must surface each one."""

    @pytest.fixture
    def profile(self, sample_profile):
        return sample_profile

    def test_rows_malformed_blank_and_duplicates(self, profile):
        assert profile.row_count == 29
        assert [row.line for row in profile.source.malformed_rows] == [25, 26]
        assert profile.source.blank_line_count == 1
        assert profile.duplicate_row_groups == ((18, 19),)

    def test_column_types(self, profile):
        types = {c.name: c.inferred_type for c in profile.columns}
        assert types == {
            "customer_id": ColumnType.INTEGER,
            "name": ColumnType.STRING,
            "email": ColumnType.STRING,
            "age": ColumnType.INTEGER,
            "signup_date": ColumnType.DATETIME,
            "country": ColumnType.STRING,
            "lifetime_value": ColumnType.FLOAT,
            "is_active": ColumnType.BOOLEAN,
        }

    def test_duplicate_ids_visible_in_distinct_count(self, profile):
        ids = profile.column("customer_id")
        assert ids.distinct_count == 27
        assert ValueCount("1020", 2) in ids.top_values

    def test_age_defects(self, profile):
        age = profile.column("age")
        assert {t.value for t in age.null_tokens} == {"N/A", "NULL"}
        assert [e.value for e in age.nonconforming_examples] == ["thirty-two"]
        assert {e.value for e in age.outliers.examples} == {"250", "-5"}

    def test_date_defects(self, profile):
        dates = profile.column("signup_date")
        assert [e.value for e in dates.nonconforming_examples] == ["2024-02-30", "not a date"]
        assert ValueCount("9/9/9", 1) in dates.text.top_patterns

    def test_value_and_flag_defects(self, profile):
        value = profile.column("lifetime_value")
        assert [e.value for e in value.nonconforming_examples] == ["1,200.50"]
        assert "99999.00" in {e.value for e in value.outliers.examples}
        assert [e.value for e in profile.column("is_active").nonconforming_examples] == ["1"]

    def test_text_defects(self, profile):
        email = profile.column("email")
        assert email.null_count == 1
        assert email.text.padded_count == 1
        assert {p.value for p in email.text.top_patterns} >= {"a.a@a", "a[a]a.a", "A.A@A.A"}
        assert profile.column("country").text.padded_count == 1
