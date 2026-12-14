"""Typed profiling results: frozen dataclasses that serialise with dataclasses.asdict."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from dq_agent.ingest import IngestReport


class ColumnType(StrEnum):
    EMPTY = "empty"
    BOOLEAN = "boolean"
    INTEGER = "integer"
    FLOAT = "float"
    DATETIME = "datetime"
    STRING = "string"


@dataclass(frozen=True)
class ValueCount:
    value: str
    count: int


@dataclass(frozen=True)
class ValueExample:
    line: int
    value: str


@dataclass(frozen=True)
class NumericStats:
    minimum: float
    maximum: float
    mean: float
    median: float
    q1: float
    q3: float
    std: float | None  # None with fewer than two values


@dataclass(frozen=True)
class OutlierReport:
    method: str
    lower_fence: float
    upper_fence: float
    count: int
    examples: tuple[ValueExample, ...]


@dataclass(frozen=True)
class TextStats:
    min_length: int
    max_length: int
    padded_count: int  # values with leading or trailing whitespace
    top_patterns: tuple[ValueCount, ...]


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    inferred_type: ColumnType
    row_count: int
    null_count: int
    null_ratio: float
    null_tokens: tuple[ValueCount, ...]  # how missing values were written, e.g. "", "N/A"
    distinct_count: int
    top_values: tuple[ValueCount, ...]
    nonconforming_count: int  # non-null values that do not fit inferred_type
    nonconforming_examples: tuple[ValueExample, ...]
    numeric: NumericStats | None
    outliers: OutlierReport | None
    text: TextStats | None


@dataclass(frozen=True)
class DatasetProfile:
    source: IngestReport
    row_count: int
    column_count: int
    duplicate_row_count: int  # extra copies beyond the first
    duplicate_row_groups: tuple[tuple[int, ...], ...]  # line numbers of identical rows
    columns: tuple[ColumnProfile, ...]

    def column(self, name: str) -> ColumnProfile:
        for profile in self.columns:
            if profile.name == name:
                return profile
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
