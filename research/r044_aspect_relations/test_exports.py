"""Test common errors in copying the offline report and its linked tables."""

import json
import pytest

import check_exports as exports
import addendum
from settings import sha


def test_percentages_and_percentage_points_use_different_units():
    r = {"rate": 4.85, "delta": -1.31, "unknown": None}
    exports.match("0.0485", exports.scaled(r, "rate%"), "rate")
    exports.match("-1.31", exports.scaled(r, "delta"), "delta")
    exports.match(None, exports.scaled(r, "unknown%"), "missing")
    with pytest.raises(ValueError):
        exports.match("0", None, "missing")
    with pytest.raises(ValueError):
        exports.match("4.85", exports.scaled(r, "rate%"), "rate")


def test_stale_supplement_is_blocked(monkeypatch, tmp_path):
    monkeypatch.setattr(addendum, "DEST", tmp_path)
    table = tmp_path / "counts.csv"
    table.write_text("n\n8\n", "utf-8")
    bound = {"tables": {"counts": sha(table)}}
    (tmp_path / "mock_verification.json").write_text(json.dumps(bound), "utf-8")
    assert addendum.checked("mock") == bound
    table.write_text("n\n9\n", "utf-8")
    with pytest.raises(ValueError):
        addendum.checked("mock")


def test_report_payload_compared_to_fresh_tables(monkeypatch, tmp_path):
    monkeypatch.setattr(exports, "DEST", tmp_path)
    dataset = {"tables": {"demo": {"data": [[1, 2]]}}}
    monkeypatch.setattr(exports, "content", lambda: dataset)
    (tmp_path / exports.TITLE).write_text(
        '<script id="data" type="application/json">' + json.dumps(dataset) + "</script>", "utf-8"
    )
    assert exports.verify_html() == {"demo": 1}
    dataset["tables"]["demo"]["data"][0][0] = 0
    with pytest.raises(ValueError):
        exports.verify_html()
