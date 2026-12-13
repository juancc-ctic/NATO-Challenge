import pandas as pd
from openpyxl import Workbook, load_workbook

from src.parsing import parse_iso_to_ms
from src.schema import TEMPLATE_COLUMNS
from src.submit import _finite_altitude, write_submission


def _template(path, timestamps):
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(list(TEMPLATE_COLUMNS))
    for index, timestamp in enumerate(timestamps):
        sheet.append([timestamp, index / 10] + [None] * (len(TEMPLATE_COLUMNS) - 2))
    workbook.save(path)


def _tracks(timestamps):
    rows = []
    for index, timestamp in enumerate(timestamps):
        row = {"ts_ms": timestamp, "track_id": f"id_{index}"}
        for column in TEMPLATE_COLUMNS[2:]:
            row[column] = "Unknown" if column in ("classification", "identity") else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def test_write_submission_counts_tracks_outside_template(tmp_path):
    timestamps = ["2024-09-16T07:27:35.000Z", "2024-09-16T07:27:35.100Z"]
    template = tmp_path / "template.xlsx"
    _template(template, timestamps)
    ts_ms = [parse_iso_to_ms(value) for value in timestamps]
    tracks = _tracks([*ts_ms, 1234567890000])
    output = tmp_path / "out.xlsx"

    result = write_submission(tracks, template, output)

    assert result == {"dropped_rows": 1, "dropped_tracks": 1}
    workbook = load_workbook(output, read_only=True)
    rows = list(workbook.active.iter_rows(values_only=True))
    assert len(rows) == 1 + 2


def test_finite_altitude_uses_floor_for_missing_values():
    assert _finite_altitude(float("nan"), 65.0) == 65.0
    assert _finite_altitude(None, 65.0) == 65.0
    assert _finite_altitude(10.0, 65.0) == 65.0
    assert _finite_altitude(100.0, 65.0) == 100.0
    assert _finite_altitude(None, None) == 0.0
