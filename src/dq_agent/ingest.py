"""Read a CSV file into a string-typed DataFrame, reporting anything unusual.

Every cell is kept as the exact string from the file: type inference happens
later, in profiling, so nothing is coerced here. Rows whose field count does not
match the header are kept out of the frame but recorded in the report with their
line number and raw fields. Exceeding a limit is an error, never a truncation.
The frame's index is the file line number on which each record ends.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

DEFAULT_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_ROWS = 200_000
DEFAULT_MAX_COLUMNS = 500
SNIFF_CHARS = 64 * 1024
CANDIDATE_DELIMITERS = ",;\t|"
ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


class IngestError(Exception):
    """The file cannot be loaded. The message says why."""


@dataclass(frozen=True)
class IngestLimits:
    max_bytes: int = DEFAULT_MAX_BYTES
    max_rows: int = DEFAULT_MAX_ROWS
    max_columns: int = DEFAULT_MAX_COLUMNS


@dataclass(frozen=True)
class MalformedRow:
    line: int
    field_count: int
    fields: tuple[str, ...]


@dataclass(frozen=True)
class IngestReport:
    path: str
    size_bytes: int
    encoding: str
    delimiter: str
    columns: tuple[str, ...]
    renamed_columns: dict[str, str]  # new name -> header text as it appeared in the file
    row_count: int
    blank_line_count: int
    malformed_rows: tuple[MalformedRow, ...]


@dataclass(frozen=True)
class LoadedCSV:
    frame: pd.DataFrame
    report: IngestReport


@dataclass
class _ParsedRecords:
    header: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    lines: list[int] = field(default_factory=list)
    malformed: list[MalformedRow] = field(default_factory=list)
    blank_lines: int = 0


def load_csv(
    path: str | Path,
    limits: IngestLimits = IngestLimits(),
    delimiter: str | None = None,
) -> LoadedCSV:
    """Load a CSV file. Raises IngestError if it cannot be read within the limits."""
    path = Path(path)
    data = read_bytes(path, limits.max_bytes)
    text, encoding = decode(data)
    delimiter = delimiter or sniff_delimiter(text)
    parsed = parse_records(text, delimiter, limits)
    columns, renamed = clean_header(parsed.header)

    frame = pd.DataFrame(
        parsed.rows,
        columns=columns,
        index=pd.Index(parsed.lines, name="line", dtype="int64"),
        dtype=object,
    )
    report = IngestReport(
        path=str(path),
        size_bytes=len(data),
        encoding=encoding,
        delimiter=delimiter,
        columns=tuple(columns),
        renamed_columns=renamed,
        row_count=len(frame),
        blank_line_count=parsed.blank_lines,
        malformed_rows=tuple(parsed.malformed),
    )
    return LoadedCSV(frame=frame, report=report)


def read_bytes(path: Path, max_bytes: int) -> bytes:
    if not path.is_file():
        raise IngestError(f"{path}: no such file")
    size = path.stat().st_size
    if size > max_bytes:
        raise IngestError(f"{path}: {size:,} bytes exceeds the limit of {max_bytes:,}")
    data = path.read_bytes()
    if b"\x00" in data:
        raise IngestError(f"{path}: contains NUL bytes; this looks like a binary or UTF-16 file, not CSV")
    return data


def decode(data: bytes) -> tuple[str, str]:
    """Decode with the first encoding that fits. latin-1 accepts any bytes, so this always succeeds."""
    for encoding in ENCODINGS:
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise AssertionError("unreachable: latin-1 decodes any byte sequence")


def sniff_delimiter(text: str) -> str:
    sample = text[:SNIFF_CHARS]
    if len(text) > SNIFF_CHARS and "\n" in sample:
        sample = sample[: sample.rindex("\n")]
    try:
        return csv.Sniffer().sniff(sample, delimiters=CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def parse_records(text: str, delimiter: str, limits: IngestLimits) -> _ParsedRecords:
    """Split text into header, well-formed rows and malformed rows.

    strict=True makes broken quoting an error instead of letting an unclosed
    quote silently swallow the rest of the file into one field.
    """
    parsed = _ParsedRecords()
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    try:
        for fields in reader:
            if not fields:
                parsed.blank_lines += 1
            elif not parsed.header:
                _check_header(fields, limits.max_columns)
                parsed.header = fields
            else:
                _add_record(parsed, fields, reader.line_num, limits.max_rows)
    except csv.Error as exc:
        raise IngestError(f"line {reader.line_num}: unparseable CSV ({exc})") from exc
    if not parsed.header:
        raise IngestError("the file is empty: no header row")
    return parsed


def _check_header(fields: list[str], max_columns: int) -> None:
    if len(fields) > max_columns:
        raise IngestError(f"header has {len(fields):,} columns, exceeding the limit of {max_columns:,}")


def _add_record(parsed: _ParsedRecords, fields: list[str], line: int, max_rows: int) -> None:
    if len(parsed.rows) + len(parsed.malformed) >= max_rows:
        raise IngestError(f"more than {max_rows:,} data rows (limit reached at line {line})")
    if len(fields) == len(parsed.header):
        parsed.rows.append(fields)
        parsed.lines.append(line)
    else:
        parsed.malformed.append(MalformedRow(line=line, field_count=len(fields), fields=tuple(fields)))


def clean_header(raw: list[str]) -> tuple[list[str], dict[str, str]]:
    """Strip names, name blank columns by position, and suffix duplicates. Every change is returned.

    A name written in the file keeps that name the first time it appears. Generated
    names avoid every name in the header, so ["id", "id", "id_2"] becomes
    ["id", "id_3", "id_2"] rather than two columns called "id_2".
    """
    stripped = [original.strip() for original in raw]
    from_file = {name for name in stripped if name}
    names: list[str] = []
    renamed: dict[str, str] = {}
    for position, (original, name) in enumerate(zip(raw, stripped), start=1):
        if not name or name in names:
            name = unique_name(name or f"column_{position}", taken=from_file.union(names))
        names.append(name)
        if name != original:
            renamed[name] = original
    return names, renamed


def unique_name(stem: str, taken: set[str]) -> str:
    """stem itself if free, otherwise the first free stem_2, stem_3, ..."""
    if stem not in taken:
        return stem
    suffix = 2
    while f"{stem}_{suffix}" in taken:
        suffix += 1
    return f"{stem}_{suffix}"
