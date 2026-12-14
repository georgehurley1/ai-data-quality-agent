"""Profile one column of string values. The series index is the file line number."""

from __future__ import annotations

from collections import Counter

import pandas as pd

from dq_agent.profiling.inference import infer_type, null_mask
from dq_agent.profiling.models import (
    ColumnProfile,
    ColumnType,
    NumericStats,
    OutlierReport,
    TextStats,
    ValueCount,
    ValueExample,
)

MAX_EXAMPLES = 5
TOP_N = 5
MIN_VALUES_FOR_OUTLIERS = 8
IQR_MULTIPLIER = 1.5
MAX_PATTERN_LENGTH = 40
NUMERIC_TYPES = (ColumnType.INTEGER, ColumnType.FLOAT)


def profile_column(name: str, raw: pd.Series) -> ColumnProfile:
    nulls = null_mask(raw)
    present = raw[~nulls]
    values = present.str.strip()
    column_type, conforming = infer_type(values)

    numbers = values[conforming].astype(float) if column_type in NUMERIC_TYPES else None
    has_numbers = numbers is not None and not numbers.empty

    return ColumnProfile(
        name=name,
        inferred_type=column_type,
        row_count=len(raw),
        null_count=int(nulls.sum()),
        null_ratio=float(nulls.mean()) if len(raw) else 0.0,
        null_tokens=value_counts(raw[nulls]),
        distinct_count=int(values.nunique()),
        top_values=value_counts(values, TOP_N),
        nonconforming_count=int((~conforming).sum()),
        nonconforming_examples=examples(values[~conforming]),
        numeric=numeric_stats(numbers) if has_numbers else None,
        outliers=find_outliers(numbers, values) if has_numbers else None,
        text=text_stats(present),
    )


def value_counts(values: pd.Series, limit: int | None = None) -> tuple[ValueCount, ...]:
    """Most frequent first; ties broken alphabetically so output is deterministic."""
    ranked = sorted(Counter(values).items(), key=lambda item: (-item[1], item[0]))
    return tuple(ValueCount(value=value, count=count) for value, count in ranked[:limit])


def examples(values: pd.Series) -> tuple[ValueExample, ...]:
    return tuple(ValueExample(line=int(line), value=value) for line, value in values.head(MAX_EXAMPLES).items())


def numeric_stats(numbers: pd.Series) -> NumericStats:
    q1, q3 = numbers.quantile([0.25, 0.75]).tolist()
    return NumericStats(
        minimum=float(numbers.min()),
        maximum=float(numbers.max()),
        mean=float(numbers.mean()),
        median=float(numbers.median()),
        q1=float(q1),
        q3=float(q3),
        std=float(numbers.std()) if len(numbers) >= 2 else None,
    )


def find_outliers(numbers: pd.Series, originals: pd.Series) -> OutlierReport | None:
    """Tukey fences: values beyond 1.5 x IQR from the quartiles. Examples show the original text."""
    if len(numbers) < MIN_VALUES_FOR_OUTLIERS:
        return None
    q1, q3 = numbers.quantile([0.25, 0.75]).tolist()
    spread = IQR_MULTIPLIER * (q3 - q1)
    lower, upper = q1 - spread, q3 + spread
    outside = numbers[(numbers < lower) | (numbers > upper)]
    return OutlierReport(
        method="iqr",
        lower_fence=float(lower),
        upper_fence=float(upper),
        count=len(outside),
        examples=examples(originals.loc[outside.index]),
    )


def text_stats(present: pd.Series) -> TextStats | None:
    if present.empty:
        return None
    lengths = present.str.len()
    return TextStats(
        min_length=int(lengths.min()),
        max_length=int(lengths.max()),
        padded_count=int((present != present.str.strip()).sum()),
        top_patterns=value_counts(present.str.strip().map(value_shape), TOP_N),
    )


def value_shape(value: str) -> str:
    """Collapse a value to its character classes: "AB-123" -> "A-9", "jo.doe@x.com" -> "a.a@a.a"."""
    shape: list[str] = []
    for char in value:
        if char.isdigit():
            symbol = "9"
        elif char.isalpha():
            symbol = "A" if char.isupper() else "a"
        else:
            symbol = char
        if not (shape and shape[-1] == symbol and symbol in "9Aa"):
            shape.append(symbol)
    return "".join(shape)[:MAX_PATTERN_LENGTH]
