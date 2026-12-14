"""Profile a whole dataset."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd

from dq_agent.ingest import IngestLimits, LoadedCSV, load_csv
from dq_agent.profiling.column import profile_column
from dq_agent.profiling.models import DatasetProfile


def profile_csv(
    path: str | Path,
    limits: IngestLimits = IngestLimits(),
    delimiter: str | None = None,
) -> DatasetProfile:
    return profile_dataset(load_csv(path, limits, delimiter))


def profile_dataset(loaded: LoadedCSV) -> DatasetProfile:
    frame = loaded.frame
    groups = find_duplicate_rows(frame)
    return DatasetProfile(
        source=loaded.report,
        row_count=len(frame),
        column_count=len(frame.columns),
        duplicate_row_count=sum(len(group) - 1 for group in groups),
        duplicate_row_groups=groups,
        columns=tuple(profile_column(name, frame[name]) for name in frame.columns),
    )


def find_duplicate_rows(frame: pd.DataFrame) -> tuple[tuple[int, ...], ...]:
    """Groups of line numbers whose rows are identical, compared as raw strings."""
    lines_by_row: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for line, row in zip(frame.index, frame.itertuples(index=False, name=None)):
        lines_by_row[row].append(int(line))
    return tuple(tuple(lines) for lines in lines_by_row.values() if len(lines) > 1)
