import pandas as pd
import pytest

from dq_agent.profiling.inference import infer_type, is_finite_float, is_null
from dq_agent.profiling.models import ColumnType


def infer(values):
    column_type, conforming = infer_type(pd.Series(values, dtype=object))
    return column_type, [v for v, ok in zip(values, conforming) if not ok]


@pytest.mark.parametrize("value", ["", "  ", "NA", "n/a", "NULL", "None", "nan", "-", " nil "])
def test_null_tokens(value):
    assert is_null(value)


@pytest.mark.parametrize("value", ["0", "no", "none given", "N/A/B"])
def test_not_null(value):
    assert not is_null(value)


@pytest.mark.parametrize("value", ["1", "-2.5", "1e3", "+.5"])
def test_finite_floats(value):
    assert is_finite_float(value)


@pytest.mark.parametrize("value", ["nan", "inf", "-Infinity", "1_000", "1,000", "abc"])
def test_not_finite_floats(value):
    assert not is_finite_float(value)


def test_integer_column_reports_nonconforming_values():
    assert infer(["1", "2", "-3", "4", "5", "6", "7", "8", "9", "ten"]) == (ColumnType.INTEGER, ["ten"])


def test_single_decimal_makes_column_float():
    assert infer(["1", "2", "3.5"]) == (ColumnType.FLOAT, [])


def test_thousands_separator_is_nonconforming():
    values = [f"{i}.00" for i in range(10)] + ["1,200.00"]
    assert infer(values) == (ColumnType.FLOAT, ["1,200.00"])


def test_boolean_tokens_any_case():
    assert infer(["true", "FALSE", "Yes", "n", "T"]) == (ColumnType.BOOLEAN, [])


def test_zero_one_column_is_integer_not_boolean():
    assert infer(["0", "1", "1", "0"]) == (ColumnType.INTEGER, [])


def test_datetime_with_invalid_and_mixed_formats():
    values = ["2024-01-15", "15/02/2024", "Mar 3, 2024", *[f"2024-04-{d:02d}" for d in range(1, 18)], "2024-02-30"]
    assert infer(values) == (ColumnType.DATETIME, ["2024-02-30"])


def test_bare_numbers_are_never_dates():
    assert infer(["5", "2024", "20240101"])[0] == ColumnType.INTEGER


def test_mostly_mixed_values_are_string():
    assert infer(["1", "two", "3", "four"]) == (ColumnType.STRING, [])


def test_empty_column():
    assert infer([]) == (ColumnType.EMPTY, [])
