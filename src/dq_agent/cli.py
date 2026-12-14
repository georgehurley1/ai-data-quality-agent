"""Command-line interface: `dq-agent profile <csv>`."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from dq_agent.ingest import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_COLUMNS,
    DEFAULT_MAX_ROWS,
    IngestError,
    IngestLimits,
)
from dq_agent.profiling import ColumnProfile, DatasetProfile, profile_csv
from dq_agent.profiling.models import ValueCount, ValueExample

EXIT_OK = 0
EXIT_INGEST_ERROR = 1


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    limits = IngestLimits(max_bytes=args.max_bytes, max_rows=args.max_rows, max_columns=args.max_columns)
    try:
        profile = profile_csv(args.csv, limits, args.delimiter)
    except IngestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INGEST_ERROR
    print(json.dumps(profile.to_dict(), indent=2) if args.json else format_profile(profile))
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dq-agent", description="AI Data Quality Agent")
    commands = parser.add_subparsers(dest="command", required=True)

    profile = commands.add_parser("profile", help="profile a CSV file deterministically")
    profile.add_argument("csv", type=Path, help="path to the CSV file")
    profile.add_argument("--json", action="store_true", help="print the full profile as JSON")
    profile.add_argument("--delimiter", type=delimiter_arg, help="override delimiter detection (use \\t for tab)")
    profile.add_argument("--max-rows", type=positive_int, default=DEFAULT_MAX_ROWS)
    profile.add_argument("--max-bytes", type=positive_int, default=DEFAULT_MAX_BYTES)
    profile.add_argument("--max-columns", type=positive_int, default=DEFAULT_MAX_COLUMNS)
    return parser


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def delimiter_arg(text: str) -> str:
    value = "\t" if text == "\\t" else text
    if len(value) != 1:
        raise argparse.ArgumentTypeError(f"must be a single character, got {text!r}")
    return value


# --- human-readable report -------------------------------------------------


def format_profile(profile: DatasetProfile) -> str:
    return "\n".join([*format_summary(profile), "", *(line for c in profile.columns for line in format_column(c))])


def format_summary(profile: DatasetProfile) -> list[str]:
    source = profile.source
    lines = [
        f"File: {source.path} ({source.size_bytes:,} bytes, {source.encoding}, delimiter {source.delimiter!r})",
        f"Rows: {profile.row_count:,} loaded, {len(source.malformed_rows)} malformed (not loaded), "
        f"{source.blank_line_count} blank lines",
        f"Columns: {profile.column_count}",
        f"Duplicate rows: {profile.duplicate_row_count}"
        + "".join(f"\n  lines {join_ints(group)}" for group in profile.duplicate_row_groups),
    ]
    for row in source.malformed_rows:
        lines.append(f"Malformed line {row.line}: {row.field_count} fields, expected {profile.column_count}: "
                     f"{source.delimiter.join(row.fields)!r}")
    for new, original in source.renamed_columns.items():
        lines.append(f"Renamed column {original!r} -> {new!r}")
    return lines


def format_column(column: ColumnProfile) -> list[str]:
    lines = [
        f"{column.name} [{column.inferred_type}]",
        f"  nulls: {column.null_count}/{column.row_count} ({column.null_ratio:.1%})"
        f"   distinct: {column.distinct_count}",
    ]
    if column.null_tokens:
        lines.append(f"  null tokens: {format_counts(column.null_tokens)}")
    if column.nonconforming_count:
        lines.append(f"  not {column.inferred_type}: {column.nonconforming_count} "
                     f"({format_examples(column.nonconforming_examples)})")
    if column.numeric:
        n = column.numeric
        lines.append(f"  range: {n.minimum:g} to {n.maximum:g}   mean: {n.mean:.4g}   median: {n.median:g}")
    if column.outliers and column.outliers.count:
        o = column.outliers
        lines.append(f"  outliers: {o.count} outside [{o.lower_fence:g}, {o.upper_fence:g}] "
                     f"({format_examples(o.examples)})")
    if column.text:
        if column.text.padded_count:
            lines.append(f"  whitespace-padded values: {column.text.padded_count}")
        lines.append(f"  patterns: {format_counts(column.text.top_patterns)}")
    if column.top_values:
        lines.append(f"  top values: {format_counts(column.top_values)}")
    return lines


def format_counts(counts: Iterable[ValueCount]) -> str:
    return ", ".join(f"{c.value!r} x{c.count}" for c in counts)


def format_examples(examples: Iterable[ValueExample]) -> str:
    return ", ".join(f"line {e.line}: {e.value!r}" for e in examples)


def join_ints(numbers: Iterable[int]) -> str:
    return ", ".join(str(n) for n in numbers)
