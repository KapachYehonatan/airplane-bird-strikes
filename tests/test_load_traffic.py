"""Tests for src/load_traffic.py on a tiny ATADS-style HTML export."""
import pytest

from src.load_traffic import load_atads

HEADER = """<tr><th>Calendar Year</th><th>Facility</th><th>AC</th><th>AT</th><th>GA</th><th>MI</th>
<th>Itin total</th><th>Civil</th><th>Mil</th><th>Local total</th><th>Total Operations</th></tr>"""


def write_export(tmp_path, rows):
    """Write an ATADS-like HTML table to a temporary .xls file."""
    body = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows)
    path = tmp_path / "atads.xls"
    path.write_text(f"<html><body><table>{HEADER}{body}</table></body></html>")
    return path


def test_load_atads_drops_subtotals_and_keeps_airport_years(tmp_path):
    path = write_export(tmp_path, [
        [2016, "ABE", 10, 20, 30, 5, 65, 15, 5, 20, 85],
        [2016, "DEN", 100, 0, 0, 0, 100, 0, 0, 0, 100],
        ["Sub-Total for 2016", "Sub-Total for 2016", 110, 20, 30, 5, 165, 15, 5, 20, 185],
        ["Total:", "", 110, 20, 30, 5, 165, 15, 5, 20, 185],
    ])
    df = load_atads(path)
    assert df["locid"].tolist() == ["ABE", "DEN"]
    assert df["year"].tolist() == [2016, 2016]
    assert df.loc[0, "total_operations"] == 85


def test_load_atads_rejects_inconsistent_totals(tmp_path):
    path = write_export(tmp_path, [[2016, "ABE", 10, 20, 30, 5, 65, 15, 5, 20, 999]])
    with pytest.raises(ValueError, match="do not add up"):
        load_atads(path)
