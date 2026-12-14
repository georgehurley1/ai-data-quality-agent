from pathlib import Path

import pytest

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "samples" / "messy_customers.csv"


@pytest.fixture
def write_csv(tmp_path):
    """Write text (UTF-8, newlines untouched) or raw bytes to a temp file and return its path."""

    def _write(content: str | bytes, name: str = "data.csv") -> Path:
        path = tmp_path / name
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8", newline="")
        return path

    return _write
