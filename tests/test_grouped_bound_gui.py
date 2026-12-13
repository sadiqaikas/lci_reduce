import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication
from lci_reduce.grouped_bound_gui import GroupedBoundPanel
from lci_reduce.gui import MainWindow
from test_grouped_bound_evaluation import configuration


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_grouped_tab_and_worker_results(qapp, tmp_path):
    config = configuration(tmp_path)
    window = MainWindow()
    assert "Grouped Bound Evaluation" in [window._tabs.tabText(i) for i in range(window._tabs.count())]
    panel = window.grouped_bound_panel
    for edit, value in ((panel.database_edit, config.database), (panel.priority_edit, config.priority_csv),
                        (panel.metadata_edit, config.metadata_json), (panel.output_edit, config.output_dir)):
        edit.setText(value)
    panel.plots_check.setChecked(False)
    panel.preview_metadata()
    assert "category-1" in panel.assessment.toPlainText()
    panel.run_evaluation()
    assert panel.running and not panel.run_button.isEnabled()
    deadline = time.monotonic() + 20
    while panel.running and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.01)
    assert not panel.running
    assert panel.report["status"] == "complete"
    assert panel.table.rowCount() == 10
    assert panel.table.item(1, 8).text() == "empty"
    assert panel.table.item(9, 4).text() == "1"
    assert panel.open_button.isEnabled()
    window.close()


def test_close_cancels_both_evaluation_workers(qapp, monkeypatch):
    window = MainWindow()
    calls = []
    for panel in (window.mapping_repair_panel, window.grouped_bound_panel):
        panel.thread = object()
        monkeypatch.setattr(panel, "cancel", lambda p=panel: calls.append(p))
    from PySide6.QtGui import QCloseEvent
    event = QCloseEvent()
    window.closeEvent(event)
    assert not event.isAccepted() and len(calls) == 2
    for panel in calls:
        panel.thread = None
    window.close()


def test_missing_inputs_refused(qapp):
    with pytest.raises(ValueError, match="Select"):
        GroupedBoundPanel().configuration()
