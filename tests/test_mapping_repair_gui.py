import os
import time
import json
from zipfile import ZipFile

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication
from lci_reduce.gui import MainWindow
from lci_reduce.mapping_repair_gui import MappingRepairPanel
from test_mapping_repair import setup_run
from test_flow_priority import make_priority_database_zip, _flow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_tab_and_explicit_mode_defaults(qapp):
    window = MainWindow()
    panel = window.mapping_repair_panel
    assert "Mapping repair evaluation" in [window._tabs.tabText(i) for i in range(window._tabs.count())]
    assert panel.mode_combo.currentData() == "selected"
    assert panel.thresholds_edit.text() == "0.90,0.95,0.99"
    assert not panel.running
    panel.mode_combo.setCurrentIndex(1)
    assert "occurring flows only" in panel.mode_combo.currentText()
    assert not panel.flow_ids_edit.isEnabled()
    window.close()


def test_gui_runs_real_engine_in_worker_and_shows_thresholds(qapp, tmp_path):
    source = make_priority_database_zip(tmp_path)
    with ZipFile(source, "a") as archive:
        archive.writestr("flows/unused.json", json.dumps(_flow("unused", "Unused")))
    config = setup_run(tmp_path, source)
    panel = MappingRepairPanel()
    panel.database_edit.setText(config.database)
    panel.priority_edit.setText(config.priority_csv)
    panel.metadata_edit.setText(config.metadata_json)
    panel.output_edit.setText(config.output_dir)
    panel.mode_combo.setCurrentIndex(1)
    panel.plots_check.setChecked(False)
    panel.preview_metadata()
    assert "categories" in panel.assessment_label.text()
    panel.run_evaluation()
    assert panel.running
    assert not panel.run_button.isEnabled()
    deadline = time.monotonic() + 20
    while panel.running and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.01)
    assert not panel.running
    assert panel.report["status"] == "complete"
    assert panel.summary_table.rowCount() == 9
    assert panel.open_button.isEnabled()
    assert "conservative_bounds_valid" in panel.details.toPlainText()
    assert "Initial unresolved flows: 4" in panel.population_label.text()
    assert "Unused elementary-flow definitions: 1 (excluded from repairs and percentages)" in panel.population_label.text()
    assert panel.summary_table.item(0, 2).text() == "2 (50.0%)"
    panel.close()


def test_gui_refuses_empty_selected_population(qapp):
    panel = MappingRepairPanel()
    for edit in (panel.database_edit, panel.priority_edit, panel.metadata_edit, panel.output_edit):
        edit.setText("placeholder")
    with pytest.raises(ValueError, match="unresolved"):
        panel.configuration()


def test_closing_main_window_requests_cooperative_cancel(qapp, monkeypatch):
    window = MainWindow()
    panel = window.mapping_repair_panel
    panel.thread = object()
    calls = []
    monkeypatch.setattr(panel, "cancel", lambda: calls.append(True))
    from PySide6.QtGui import QCloseEvent
    event = QCloseEvent()
    window.closeEvent(event)
    assert not event.isAccepted()
    assert calls == [True]
    panel.thread = None
    window.close()
