import csv
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from lci_reduce.priority_analyser_gui import PriorityAnalyserPanel


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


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
            "flow_id": "flow-a",
            "flow_name": "Alpha",
            "compartment": "air",
            "subcompartment": "urban air",
            "reference_unit": "kg",
            "occurrence_count": "5",
            "characterised_occurrence_count": "5",
            "max_local_share": "0.7",
            "peak_process_id": "P1",
            "peak_process_name": "P1",
            "peak_method_id": "M1",
            "peak_method_name": "Method",
            "peak_category_id": "C1",
            "peak_category_name": "Climate",
            "peak_cf_context_id": "exact",
            "peak_cf_context_kind": "exact",
            "peak_side": "+",
            "peak_tie_count": "1",
            "outside_peak_context_max": "0.2",
        },
        {
            "flow_id": "flow-b",
            "flow_name": "Beta",
            "compartment": "water",
            "subcompartment": "fresh water",
            "reference_unit": "kg",
            "occurrence_count": "3",
            "characterised_occurrence_count": "2",
            "max_local_share": "0.4",
            "peak_process_id": "P2",
            "peak_process_name": "P2",
            "peak_method_id": "M1",
            "peak_method_name": "Method",
            "peak_category_id": "C2",
            "peak_category_name": "Water",
            "peak_cf_context_id": "exact",
            "peak_cf_context_kind": "exact",
            "peak_side": "-",
            "peak_tie_count": "2",
            "outside_peak_context_max": "0.4",
        },
        {
            "flow_id": "flow-c",
            "flow_name": "Gamma",
            "compartment": "",
            "subcompartment": "",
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


def test_loading_dataset_populates_exposure_table(tmp_path: Path, qapp) -> None:
    csv_path = _write_priority_csv(tmp_path / "priority.csv")
    panel = PriorityAnalyserPanel()
    panel.priority_csv_edit.setText(str(csv_path))
    panel.load_priority_file()
    QApplication.processEvents()

    assert panel.dataset is not None
    assert panel.status_label.text() == "Loaded 3 flows from priority.csv."
    assert "Exposed flows: 2" in panel.summary_label.text()
    assert "max exposure: 0.7" in panel.summary_label.text()
    assert panel.top_table.rowCount() == 3
    assert panel.top_table.item(0, 1).text() == "flow-a"


def test_search_filters_top_exposure_table(tmp_path: Path, qapp) -> None:
    csv_path = _write_priority_csv(tmp_path / "priority.csv")
    panel = PriorityAnalyserPanel()
    panel.priority_csv_edit.setText(str(csv_path))
    panel.load_priority_file()
    panel.search_edit.setText("beta")
    QApplication.processEvents()

    assert panel.top_table.rowCount() == 1
    assert panel.top_table.item(0, 1).text() == "flow-b"


def test_analyse_selected_text_reports_group_bounds(tmp_path: Path, qapp) -> None:
    csv_path = _write_priority_csv(tmp_path / "priority.csv")
    panel = PriorityAnalyserPanel()
    panel.priority_csv_edit.setText(str(csv_path))
    panel.load_priority_file()
    panel.selection_edit.setPlainText("flow-a\nBeta\nmissing")
    panel.analyse_selected_text()

    output = panel.selection_result_box.toPlainText()
    assert "Grouped exposure is bounded" in output
    assert "Selected: 2" in output
    assert "Unmatched: missing" in output


def test_export_actions_write_ranked_csv_and_summary_json(
    tmp_path: Path,
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _write_priority_csv(tmp_path / "priority.csv")
    ranked_path = tmp_path / "ranked.csv"
    summary_path = tmp_path / "summary.json"
    panel = PriorityAnalyserPanel()
    panel.priority_csv_edit.setText(str(csv_path))
    panel.load_priority_file()

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *args, **kwargs: QMessageBox.Ok))
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(ranked_path), "CSV files (*.csv)")),
    )
    panel.export_ranked_csv()
    assert ranked_path.exists()

    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(summary_path), "JSON files (*.json)")),
    )
    panel.export_summary_json()
    assert summary_path.exists()
