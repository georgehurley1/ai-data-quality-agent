"""Null detection and type inference over string values.

A column gets a type when at least CONFORMANCE_THRESHOLD of its non-null values
fit it. The values that do not fit are returned so they can be reported, not
coerced away.
"""

from __future__ import annotations

import math
import re

import pandas as pd

from dq_agent.profiling.models import ColumnType

CONFORMANCE_THRESHOLD = 0.9
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none", "nan", "nil", "-"})
TRUE_TOKENS = frozenset({"true", "t", "yes", "y"})
FALSE_TOKENS = frozenset({"false", "f", "no", "n"})

_INTEGER_PATTERN = r"[+-]?\d+"
# Only values shaped like dates are handed to the date parser, so "5" or "2024" never become dates.
_DATE_LIKE = re.compile(
    r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"
    r"|\d{1,2} [A-Za-z]{3,9}\.?,? \d{4}"
    r"|[A-Za-z]{3,9}\.? \d{1,2},? \d{4}"
)


def is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def null_mask(values: pd.Series) -> pd.Series:
    return values.str.strip().str.lower().isin(NULL_TOKENS)


def is_finite_float(value: str) -> bool:
    if "_" in value:  # float() accepts "1_000"; a CSV value like that is not a clean number
        return False
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


def datetime_mask(values: pd.Series) -> pd.Series:
    date_like = values.str.match(_DATE_LIKE)
    parsed = pd.to_datetime(values.where(date_like), format="mixed", errors="coerce")
    return parsed.notna()


def conformance_masks(values: pd.Series) -> dict[ColumnType, pd.Series]:
    """For each candidate type, which of these stripped, non-null values fit it."""
    lowered = values.str.lower()
    return {
        ColumnType.BOOLEAN: lowered.isin(TRUE_TOKENS | FALSE_TOKENS),
        ColumnType.INTEGER: values.str.fullmatch(_INTEGER_PATTERN),
        ColumnType.FLOAT: values.map(is_finite_float).astype(bool),
        ColumnType.DATETIME: datetime_mask(values),
    }


def infer_type(values: pd.Series) -> tuple[ColumnType, pd.Series]:
    """Return the column type and a mask of the values that conform to it.

    values must be stripped and non-null. A numeric column is INTEGER only when
    every value that parses as a number is a whole number; one "34.5" makes it FLOAT.
    """
    if values.empty:
        return ColumnType.EMPTY, pd.Series(dtype=bool, index=values.index)
    masks = conformance_masks(values)
    ratios = {column_type: float(mask.mean()) for column_type, mask in masks.items()}

    if ratios[ColumnType.BOOLEAN] >= CONFORMANCE_THRESHOLD:
        return ColumnType.BOOLEAN, masks[ColumnType.BOOLEAN]
    if ratios[ColumnType.FLOAT] >= CONFORMANCE_THRESHOLD:
        if ratios[ColumnType.INTEGER] == ratios[ColumnType.FLOAT]:
            return ColumnType.INTEGER, masks[ColumnType.INTEGER]
        return ColumnType.FLOAT, masks[ColumnType.FLOAT]
    if ratios[ColumnType.DATETIME] >= CONFORMANCE_THRESHOLD:
        return ColumnType.DATETIME, masks[ColumnType.DATETIME]
    return ColumnType.STRING, pd.Series(True, index=values.index)
