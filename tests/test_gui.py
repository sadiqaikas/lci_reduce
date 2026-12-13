import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from lci_reduce.gui import MainWindow
from lci_reduce import gui
from lci_reduce.method_family_batch import MethodFamilyBatchResult


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_method_selection_fields_expose_help_text(qapp) -> None:
    window = MainWindow()
    assert window.selection_edit.text() == "all"
    assert window.priority_selection_edit.text() == "all"
    assert window.diagnostic_selection_edit.text() == "all"
    assert window.selection_help_button.text() == "?"
    assert window.priority_selection_help_button.text() == "?"
    assert window.diagnostic_selection_help_button.text() == "?"
    assert "family:<text>" in window.selection_edit.toolTip()
    assert "method:IPCC 2021" in window.priority_selection_edit.toolTip()
    assert "family:<text>" in window.diagnostic_selection_edit.toolTip()


def test_all_method_families_option_dispatches_without_changing_existing_selection(qapp, monkeypatch) -> None:
    window = MainWindow()
    assert not window.all_families_checkbox.isChecked()
    window.selection_edit.setText("family:ReCiPe")
    window.all_families_checkbox.setChecked(True)
    assert not window.selection_edit.isEnabled()
    window.database_edit.setText("/tmp/input.zip")
    window.output_edit.setText("/tmp/out")
    workers = []
    monkeypatch.setattr(window, "_start_reduction_worker", lambda worker, **kwargs: workers.append(worker))
    window.run_create()
    assert workers[0].method_selection == "all-families"
    calls = []
    monkeypatch.setattr(gui, "create_command", lambda **kwargs: calls.append(kwargs))
    workers[0].run()
    assert calls[0]["method_selection"] == "all-families"
    assert window.priority_selection_edit.text() == "all"
    window.all_families_checkbox.setChecked(False)
    assert window.selection_edit.isEnabled()
    assert window.selection_edit.text() == "family:ReCiPe"
    window.run_create()
    assert workers[1].method_selection == "family:ReCiPe"


def test_batch_result_shows_summary_and_separate_zip_paths(qapp) -> None:
    window = MainWindow()
    window._handle_create_result(MethodFamilyBatchResult("summary.csv", "summary.json", {
        "status": "completed", "methods": [{
            "method_id": "m", "method_name": "Method", "status": "completed",
            "output_zip": "method/reduced_database.zip", "n_elementary_before": 10,
            "n_elementary_removed": 4, "reduction_percent_elementary": 40.0,
        }],
    }))
    assert "summary.csv" in window.output_box.toPlainText()
    assert "method/reduced_database.zip" in window.output_box.toPlainText()
    assert "removed 4/10" in window.status_box.toPlainText()


@pytest.mark.parametrize("accepted", [True, False])
def test_database_method_picker_uses_real_methods_and_preserves_cancel(qapp, tmp_path, monkeypatch, accepted):
    from test_cli_smoke import make_method_reference_database_zip

    database = make_method_reference_database_zip(tmp_path)
    original = database.read_bytes()
    window = MainWindow()
    window.database_edit.setText(str(database))
    window.methods_edit.setText("/tmp/external.zip")
    window.selection_edit.setText("family:original")
    window.all_families_checkbox.setChecked(True)
    workers = []
    monkeypatch.setattr(window, "_start_reduction_worker", lambda worker, **kwargs: workers.append(worker))
    labels_seen = []

    def choose(dialog):
        labels_seen.extend(dialog.method_list.item(i).text() for i in range(dialog.method_list.count()))
        assert any("clears the optional external methods input" in label.text()
                   for label in dialog.findChildren(gui.QLabel))
        for i in range(dialog.method_list.count()):
            dialog.method_list.item(i).setCheckState(gui.Qt.CheckState.Checked if i == 0 else gui.Qt.CheckState.Unchecked)
        return gui.QDialog.DialogCode.Accepted if accepted else gui.QDialog.DialogCode.Rejected

    monkeypatch.setattr(gui.MethodFamilyPicker, "exec", choose)
    window.choose_method_button.click()
    assert workers[0].database == str(database)
    assert workers[0].methods is None
    workers[0].run()
    assert labels_seen
    assert "categories" in labels_seen[0]
    if accepted:
        assert window.selection_edit.text() == "selected-families:" + labels_seen[0].rsplit(" | ", 1)[1]
        assert not window.all_families_checkbox.isChecked()
        assert window.methods_edit.text() == ""
    else:
        assert window.selection_edit.text() == "family:original"
        assert window.all_families_checkbox.isChecked()
        assert window.methods_edit.text() == "/tmp/external.zip"
    assert database.read_bytes() == original


def test_method_picker_distinguishes_same_names_and_groups_categories(qapp, monkeypatch):
    window = MainWindow()
    window.database_edit.setText("/tmp/db.zip")
    window._method_picker_database = "/tmp/db.zip"
    categories = [
        {"method_id": mid, "method_name": "Same name", "category_id": cid}
        for mid, cid in [("b", "c3"), ("a", "c2"), ("a", "c1")]
    ]

    def choose(dialog):
        labels = [dialog.method_list.item(i).text() for i in range(dialog.method_list.count())]
        assert labels == ["Same name | 2 categories | a", "Same name | 1 categories | b"]
        ok = dialog.buttons.button(gui.QDialogButtonBox.StandardButton.Ok)
        assert not ok.isEnabled()
        for i in range(dialog.method_list.count()):
            dialog.method_list.item(i).setCheckState(gui.Qt.CheckState.Checked)
        assert ok.isEnabled()
        return gui.QDialog.DialogCode.Accepted

    monkeypatch.setattr(gui.MethodFamilyPicker, "exec", choose)
    window._show_database_method_picker({"lcia_categories": categories})
    assert window.selection_edit.text() == "selected-families:a,b"
    window.output_edit.setText("/tmp/out")
    workers = []
    monkeypatch.setattr(window, "_start_reduction_worker", lambda worker, **kwargs: workers.append(worker))
    window.run_create()
    calls = []
    monkeypatch.setattr(gui, "create_command", lambda **kwargs: calls.append(kwargs))
    workers[0].run()
    assert calls[0]["method_selection"] == "selected-families:a,b"
    assert calls[0]["database"] == "/tmp/db.zip"


def test_method_picker_restores_existing_checks_and_cancel_keeps_batch(qapp, monkeypatch):
    window = MainWindow()
    window.database_edit.setText("/tmp/db.zip")
    window._method_picker_database = "/tmp/db.zip"
    window.selection_edit.setText("selected-families:a,b")

    def cancel(dialog):
        assert dialog.selected_method_ids() == ["a", "b"]
        dialog.method_list.item(0).setCheckState(gui.Qt.CheckState.Unchecked)
        return gui.QDialog.DialogCode.Rejected

    monkeypatch.setattr(gui.MethodFamilyPicker, "exec", cancel)
    window._show_database_method_picker({"lcia_categories": [
        {"method_id": mid, "method_name": mid, "category_id": mid + "-cat"} for mid in ["a", "b", "c"]
    ]})
    assert window.selection_edit.text() == "selected-families:a,b"


def test_method_picker_handles_empty_or_stale_database_without_changing_selection(qapp, monkeypatch):
    window = MainWindow()
    window.database_edit.setText("/tmp/db.zip")
    window._method_picker_database = "/tmp/db.zip"
    notices = []
    monkeypatch.setattr(gui.QMessageBox, "information", lambda *args: notices.append(args))
    window._show_database_method_picker({"lcia_categories": []})
    assert len(notices) == 1
    window.database_edit.setText("/tmp/other.zip")
    window._show_database_method_picker({"lcia_categories": []})
    assert len(notices) == 1
    assert "Database changed" in window.status_box.toPlainText()
    assert window.selection_edit.text() == "all"


def test_cli_info_commands_track_entered_paths(qapp) -> None:
    window = MainWindow()
    window.database_edit.setText("/tmp/source db.zip")
    window.methods_edit.setText("/tmp/methods set.zip")
    window.output_edit.setText("/tmp/out dir")

    window._sync_cli_info_fields_from_forms()
    window.cli_profile_name_edit.setText("demo")
    window.cli_output_path_edit.setText("/tmp/out dir")
    window.cli_priority_csv_path_edit.setText("/tmp/out dir/lcia_flow_priority.csv")
    window.cli_metadata_json_path_edit.setText("/tmp/out dir/lcia_flow_priority_metadata.json")
    window._refresh_cli_commands()

    inspect_command = window.cli_command_boxes["1. Inspect Before You Run"].toPlainText()
    create_command = window.cli_command_boxes["2. Create A Lite Database"].toPlainText()
    analyse_command = window.cli_command_boxes["5. Analyse An Existing Priority File"].toPlainText()

    assert "# Inspect demo before any write operation" in inspect_command
    assert "--database '/tmp/source db.zip'" in inspect_command
    assert "--methods '/tmp/methods set.zip'" in inspect_command
    assert "--output '/tmp/out dir'" in create_command
    assert "--priority-csv" in analyse_command
    assert "--metadata-json" in analyse_command


def test_cli_info_copy_all_commands_updates_clipboard(qapp) -> None:
    window = MainWindow()
    window.copy_all_cli_commands()

    clipboard_text = QApplication.clipboard().text()
    assert "1. Inspect Before You Run" in clipboard_text
    assert "lci_reduce create" in clipboard_text


def test_greedy_exact_tab_defaults(qapp) -> None:
    window = MainWindow()
    assert window.diagnostic_sign_mode_combo.currentData() == "both"
    assert window.diagnostic_tau_edit.text() == "0.95"
    assert window.diagnostic_process_edit.placeholderText() == "Exact process name or UUID"
    assert window.allow_water_mass_volume_override.isChecked() is False
    assert window.priority_allow_water_mass_volume_override.isChecked() is False
    assert window.diagnostic_allow_water_mass_volume_override.isChecked() is False


def test_ambiguity_tab_defaults(qapp) -> None:
    window = MainWindow()
    tab_widget = window.centralWidget().layout().itemAt(0).widget()
    tab_labels = [tab_widget.tabText(index) for index in range(tab_widget.count())]

    assert "Explore ambiguities (JSON-LD)" not in tab_labels
    assert window.ambiguity_selection_edit.text() == "all"
    assert window.priority_tolerance_edit.text() == "1e-12"
    assert window.ambiguity_tolerance_edit.text() == "1e-12"
    assert window.ambiguity_strict_units.isChecked() is True
    assert window.ambiguity_allow_water_mass_volume_override.isChecked() is False
    assert window.ambiguity_button is not None


def test_xml_spold_widgets_are_not_present(qapp) -> None:
    window = MainWindow()
    tab_widget = window.centralWidget().layout().itemAt(0).widget()
    tab_labels = [tab_widget.tabText(index) for index in range(tab_widget.count())]

    assert all("XML" not in label for label in tab_labels)
    assert all("SPOLD" not in label for label in tab_labels)
    assert "Greedy vs exact" not in tab_labels
    assert "Priority -> GLAD" in tab_labels
