from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from lci_reduce.priority_analyser import (
    BASE_PRIORITY_COLUMNS,
    PriorityAnalysisError,
    analyse_selected_group,
    build_priority_summary,
    filter_priority_rows,
    load_priority_dataset,
    match_mixed_flow_items,
    rank_rows_by_exposure,
)


def _priority_row(**overrides: str) -> dict[str, str]:
    row = {
        "flow_id": "flow-default",
        "flow_name": "Default flow",
        "compartment": "air",
        "subcompartment": "urban air",
        "reference_unit": "kg",
        "occurrence_count": "1",
        "characterised_occurrence_count": "1",
        "max_local_share": "0",
        "peak_process_id": "",
        "peak_process_name": "",
        "peak_method_id": "",
        "peak_method_name": "",
        "peak_category_id": "",
        "peak_category_name": "",
        "peak_cf_context_kind": "",
        "peak_cf_context_id": "",
        "peak_side": "",
        "peak_tie_count": "0",
        "outside_peak_context_max": "0",
    }
    row.update(overrides)
    return row


def _write_priority_csv(
    path: Path,
    rows: list[dict[str, str]],
    fieldnames: list[str] | None = None,
) -> Path:
    actual_fieldnames = fieldnames or BASE_PRIORITY_COLUMNS
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=actual_fieldnames)
        writer.writeheader()
        writer.writerows([{field: row.get(field, "") for field in actual_fieldnames} for row in rows])
    return path


@pytest.mark.parametrize("share_column", ["max_local_share", "exposure_max"])
def test_load_priority_dataset_validates_exposure_schema(tmp_path: Path, share_column: str) -> None:
    csv_path = _write_priority_csv(
        tmp_path / "priority.csv",
        [_priority_row(flow_id="A", flow_name="A", max_local_share="0.4")],
    )
    csv_path.write_text(csv_path.read_text().replace("max_local_share", share_column))
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps({"algorithm": "lcia_context_exposure_flow_priority"}), encoding="utf-8")

    dataset = load_priority_dataset(csv_path, metadata_path)

    assert dataset.metadata["algorithm"] == "lcia_context_exposure_flow_priority"
    assert dataset.rows_by_flow_id["A"].exposure_max == pytest.approx(0.4)


def test_load_priority_dataset_rejects_outside_peak_above_exposure(tmp_path: Path) -> None:
    csv_path = _write_priority_csv(
        tmp_path / "priority.csv",
        [
            _priority_row(
                flow_id="A",
                flow_name="A",
                max_local_share="0.2",
                outside_peak_context_max="0.3",
            )
        ],
    )

    with pytest.raises(PriorityAnalysisError, match="outside_peak_context_max greater than max_local_share"):
        load_priority_dataset(csv_path)


def test_rank_rows_by_exposure_uses_outside_peak_and_ties(tmp_path: Path) -> None:
    csv_path = _write_priority_csv(
        tmp_path / "priority.csv",
        [
            _priority_row(flow_id="A", flow_name="A", max_local_share="0.5", outside_peak_context_max="0.1"),
            _priority_row(flow_id="B", flow_name="B", max_local_share="0.7", outside_peak_context_max="0.0"),
            _priority_row(flow_id="C", flow_name="C", max_local_share="0.5", outside_peak_context_max="0.2"),
        ],
    )
    dataset = load_priority_dataset(csv_path)

    assert [row.flow_id for row in rank_rows_by_exposure(dataset.rows)] == ["B", "C", "A"]


def test_group_bound_uses_peak_context_and_outside_peak_formula(tmp_path: Path) -> None:
    csv_path = _write_priority_csv(
        tmp_path / "priority.csv",
        [
            _priority_row(
                flow_id="A",
                flow_name="A",
                max_local_share="0.5",
                peak_process_id="P1",
                outside_peak_context_max="0.2",
            ),
            _priority_row(
                flow_id="B",
                flow_name="B",
                max_local_share="0.4",
                peak_process_id="P1",
                outside_peak_context_max="0.1",
            ),
            _priority_row(
                flow_id="C",
                flow_name="C",
                max_local_share="0.3",
                peak_process_id="P2",
                outside_peak_context_max="0.05",
            ),
        ],
    )
    dataset = load_priority_dataset(csv_path)

    result = analyse_selected_group(dataset.rows)

    assert result.lower_bound == pytest.approx(0.9)
    assert result.upper_bound == pytest.approx(0.95)
    assert result.exact_exposure is None


def test_single_selected_flow_reports_exact_exposure(tmp_path: Path) -> None:
    csv_path = _write_priority_csv(
        tmp_path / "priority.csv",
        [_priority_row(flow_id="A", flow_name="A", max_local_share="0.42", peak_process_id="P1")],
    )
    dataset = load_priority_dataset(csv_path)

    result = analyse_selected_group(dataset.rows)

    assert result.lower_bound == pytest.approx(0.42)
    assert result.upper_bound == pytest.approx(0.42)
    assert result.exact_exposure == pytest.approx(0.42)


def test_filter_and_match_helpers_use_exposure_schema(tmp_path: Path) -> None:
    csv_path = _write_priority_csv(
        tmp_path / "priority.csv",
        [
            _priority_row(flow_id="A", flow_name="Methane", max_local_share="0.1", characterised_occurrence_count="2"),
            _priority_row(flow_id="B", flow_name="Carbon dioxide", max_local_share="0", characterised_occurrence_count="0"),
            _priority_row(flow_id="C", flow_name="Carbon dioxide", max_local_share="0.4", characterised_occurrence_count="1"),
        ],
    )
    dataset = load_priority_dataset(csv_path)

    exposed = filter_priority_rows(dataset, exposed_only=True)
    match = match_mixed_flow_items(dataset, ["A", "Carbon dioxide", "missing"])

    assert [row.flow_id for row in exposed] == ["A", "C"]
    assert match.matched_flow_ids == ["A"]
    assert match.unmatched_items == ["missing"]
    assert match.ambiguous_items["Carbon dioxide"] == [
        "B | Carbon dioxide | air/urban air | kg",
        "C | Carbon dioxide | air/urban air | kg",
    ]


def test_build_priority_summary_includes_selected_flow_bounds(tmp_path: Path) -> None:
    csv_path = _write_priority_csv(
        tmp_path / "priority.csv",
        [
            _priority_row(flow_id="A", flow_name="A", max_local_share="0.5", peak_process_id="P1"),
            _priority_row(flow_id="B", flow_name="B", max_local_share="0.1", peak_process_id="P2"),
        ],
    )
    dataset = load_priority_dataset(csv_path)

    summary = build_priority_summary(dataset, top_n=1, selected_rows=dataset.rows)

    assert summary["overview"]["exposed_flows"] == 2
    assert summary["top_by_exposure"][0]["flow_id"] == "A"
    assert summary["selected_flow_analysis"]["lower_bound_exposure"] == pytest.approx(0.5)
