from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from lca_flowkit.analysis import analyse_flows
from lca_flowkit.errors import AnalysisError


FIELDNAMES = [
    "flow_id",
    "flow_name",
    "compartment",
    "subcompartment",
    "reference_unit",
    "occurrence_count",
    "characterised_occurrence_count",
    "max_local_share",
    "peak_process_id",
    "peak_process_name",
    "peak_method_id",
    "peak_method_name",
    "peak_category_id",
    "peak_category_name",
    "peak_cf_context_kind",
    "peak_cf_context_id",
    "peak_side",
    "peak_tie_count",
    "outside_peak_context_max",
]


def _write_priority_csv(path: Path) -> Path:
    rows = [
        {
            "flow_id": "A",
            "flow_name": "Alpha",
            "compartment": "air",
            "subcompartment": "urban air",
            "reference_unit": "kg",
            "occurrence_count": "1",
            "characterised_occurrence_count": "1",
            "max_local_share": "0.5",
            "peak_process_id": "P1",
            "peak_process_name": "P1",
            "peak_method_id": "M",
            "peak_method_name": "Method",
            "peak_category_id": "C",
            "peak_category_name": "Climate",
            "peak_cf_context_id": "exact",
            "peak_cf_context_kind": "exact",
            "peak_side": "+",
            "peak_tie_count": "1",
            "outside_peak_context_max": "0.2",
        },
        {
            "flow_id": "B",
            "flow_name": "Beta",
            "compartment": "air",
            "subcompartment": "urban air",
            "reference_unit": "kg",
            "occurrence_count": "1",
            "characterised_occurrence_count": "1",
            "max_local_share": "0.4",
            "peak_process_id": "P1",
            "peak_process_name": "P1",
            "peak_method_id": "M",
            "peak_method_name": "Method",
            "peak_category_id": "C",
            "peak_category_name": "Climate",
            "peak_cf_context_id": "exact",
            "peak_cf_context_kind": "exact",
            "peak_side": "+",
            "peak_tie_count": "2",
            "outside_peak_context_max": "0.1",
        },
        {
            "flow_id": "C",
            "flow_name": "Shared",
            "compartment": "water",
            "subcompartment": "fresh water",
            "reference_unit": "kg",
            "occurrence_count": "1",
            "characterised_occurrence_count": "1",
            "max_local_share": "0.3",
            "peak_process_id": "P2",
            "peak_process_name": "P2",
            "peak_method_id": "M",
            "peak_method_name": "Method",
            "peak_category_id": "E",
            "peak_category_name": "Eutrophication",
            "peak_cf_context_id": "exact",
            "peak_cf_context_kind": "exact",
            "peak_side": "-",
            "peak_tie_count": "1",
            "outside_peak_context_max": "0.05",
        },
        {
            "flow_id": "D",
            "flow_name": "Shared",
            "compartment": "water",
            "subcompartment": "fresh water",
            "reference_unit": "kg",
            "occurrence_count": "1",
            "characterised_occurrence_count": "0",
            "max_local_share": "0",
            "peak_process_id": "",
            "peak_process_name": "",
            "peak_method_id": "",
            "peak_method_name": "",
            "peak_category_id": "",
            "peak_category_name": "",
            "peak_cf_context_id": "",
            "peak_cf_context_kind": "",
            "peak_side": "",
            "peak_tie_count": "0",
            "outside_peak_context_max": "0",
        },
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.mark.parametrize("share_column", ["max_local_share", "exposure_max"])
def test_grouped_flow_analyser_bounds_and_warning(tmp_path: Path, share_column: str) -> None:
    csv_path = _write_priority_csv(tmp_path / "priority.csv")
    csv_path.write_text(csv_path.read_text().replace("max_local_share", share_column))
    metadata_path = tmp_path / "priority.json"
    metadata_path.write_text(json.dumps({"algorithm": "lcia_context_exposure_flow_priority"}), encoding="utf-8")

    report = analyse_flows(
        str(csv_path),
        str(metadata_path),
        flow_ids=["A", "B"],
        top_n=5,
    )

    assert report.exposure_bounds["lower_bound_exposure"] == pytest.approx(0.9)
    assert report.exposure_bounds["upper_bound_exposure"] == pytest.approx(0.9)
    assert report.exposure_bounds["exact_exposure"] == pytest.approx(0.9)
    assert not report.warnings


def test_analyser_reports_ambiguous_name_matches(tmp_path: Path) -> None:
    csv_path = _write_priority_csv(tmp_path / "priority.csv")
    report = analyse_flows(str(csv_path), flow_names=["Shared"])

    assert report.matched_flow_ids == []
    assert report.ambiguous_names == {"Shared": ["C", "D"]}


def test_all_flows_selects_entire_priority_file(tmp_path: Path) -> None:
    csv_path = _write_priority_csv(tmp_path / "priority.csv")
    report = analyse_flows(str(csv_path), all_flows=True)

    assert report.matched_flow_ids == ["A", "B", "C", "D"]
    assert report.unmatched_flow_ids == []
    assert report.unmatched_flow_names == []
    assert report.ambiguous_names == {}


def test_all_flows_rejects_explicit_selectors(tmp_path: Path) -> None:
    csv_path = _write_priority_csv(tmp_path / "priority.csv")

    with pytest.raises(AnalysisError, match="all_flows=True cannot be combined"):
        analyse_flows(str(csv_path), flow_ids=["A"], all_flows=True)
    with pytest.raises(AnalysisError, match="all_flows=True cannot be combined"):
        analyse_flows(str(csv_path), flow_names=["Alpha"], all_flows=True)


def test_analyser_requires_any_selection_mode(tmp_path: Path) -> None:
    csv_path = _write_priority_csv(tmp_path / "priority.csv")

    with pytest.raises(AnalysisError, match="Provide flow_ids or flow_names, or set all_flows=True"):
        analyse_flows(str(csv_path))


def test_result_types_filters_analysis_sections(tmp_path: Path) -> None:
    csv_path = _write_priority_csv(tmp_path / "priority.csv")

    report = analyse_flows(
        str(csv_path),
        flow_ids=["A", "B"],
        result_types=["exposure_flows", "coverage_summary"],
    )

    assert report.requested_result_types == ["exposure_flows", "coverage_summary"]
    assert report.exposure_flows is not None
    assert report.selected_flows == report.exposure_flows
    assert report.coverage_summary is not None
    assert report.exposure_bounds is None
    assert report.peak_contexts is None
    assert report.top_n_repair is None
    assert report.least_n_repair is None


def test_result_types_rejects_unknown_section(tmp_path: Path) -> None:
    csv_path = _write_priority_csv(tmp_path / "priority.csv")

    with pytest.raises(AnalysisError, match="Unsupported result type"):
        analyse_flows(str(csv_path), flow_ids=["A"], result_types=["not_a_section"])
